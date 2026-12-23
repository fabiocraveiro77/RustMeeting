use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::{error, info};

use crate::state::{
    normalize_preference_language, AppPreferences, ConsolidatedTurn, LlmProvider, NewActionItem,
    SessionState, SpeakerId,
};

#[derive(Debug, Deserialize, Serialize)]
struct LlmTasksEnvelope {
    #[serde(default, alias = "action_items")]
    tasks: Vec<LlmTaskItem>,
}

#[derive(Debug, Deserialize, Serialize)]
struct LlmTaskItem {
    #[serde(default)]
    participant_id: Option<serde_json::Value>,
    #[serde(default, alias = "participant")]
    participant_name: String,
    #[serde(default, alias = "task")]
    description: String,
    #[serde(default)]
    deadline: Option<String>,
    #[serde(default)]
    source_quote: Option<String>,
}

/// Extracts action items grouped by participant using a two-layer pipeline:
/// 1) Conversational context preprocessing (merged turns with timestamps & real names)
///    sent to the configured LLM API (OpenAI-compatible or local Ollama) with few-shot
///    PT/EN prompting and resilient JSON parsing.
/// 2) High-coverage offline semantic heuristic extractor (PT/EN) with adjacent-turn
///    delegation-acceptance resolution as an automatic fallback.
///
/// Returns `(items, status_banner, optional_llm_error_message)`.
pub async fn extract_action_items(
    state: &SessionState,
    prefs: &AppPreferences,
) -> (Vec<NewActionItem>, String, Option<String>) {
    if state.segments.is_empty() {
        return (
            Vec::new(),
            "Nenhum segmento transcrito para analisar.".to_string(),
            None,
        );
    }

    if prefs.llm_enabled && !prefs.llm_base_url.trim().is_empty() {
        match extract_via_llm(state, prefs).await {
            Ok(items) => {
                let count = items.len();
                return (
                    items,
                    format!(
                        "Tarefas extraídas via LLM ({}): {count} item(ns).",
                        prefs.llm_model
                    ),
                    None,
                );
            }
            Err(err) => {
                let err_msg = format!("{err:#}");
                error!(
                    "Falha na extração de tarefas via LLM ({err_msg}); acionando fallback heurístico offline."
                );
                let items = extract_tasks_heuristic_with_lang(state, &prefs.whisper_language);
                let count = items.len();
                return (
                    items,
                    format!(
                        "LLM falhou — fallback heurístico extraiu {count} tarefa(s)."
                    ),
                    Some(format!("Erro na requisição LLM: {err_msg}")),
                );
            }
        }
    }

    let items = extract_tasks_heuristic_with_lang(state, &prefs.whisper_language);
    let count = items.len();
    let lang_label = normalize_preference_language(&prefs.whisper_language);
    (
        items,
        format!("Extrator offline ({lang_label}) identificou {count} tarefa(s)."),
        None,
    )
}

async fn extract_via_llm(
    state: &SessionState,
    prefs: &AppPreferences,
) -> Result<Vec<NewActionItem>> {
    let turns = state.consolidate_turns();
    let transcript = state.format_consolidated_transcript();
    let participant_catalog: Vec<String> = state
        .participants
        .iter()
        .map(|p| format!("- id=\"{}\": {}", p.id, p.display_name))
        .collect();

    let system_prompt = build_llm_system_prompt();
    let lang_pref = normalize_preference_language(&prefs.whisper_language);
    let lang_instruction = match lang_pref.as_str() {
        "pt-BR" => "Idioma obrigatório para descrições e prazos: Português (pt-BR).",
        "en-US" => "Mandatory output language for descriptions and deadlines: English (en-US).",
        _ => "Idioma preferencial: manter o mesmo idioma predominante da transcrição (PT-BR ou EN).",
    };

    let user_prompt = format!(
        "{lang_instruction}\n\nParticipantes conhecidos:\n{}\n- id=\"unrecognized\": Não reconhecido\n\nTranscrição consolidada:\n{}",
        if participant_catalog.is_empty() {
            "- (nenhum participante identificado ainda)".to_string()
        } else {
            participant_catalog.join("\n")
        },
        transcript
    );

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .context("Falha ao construir cliente HTTP para LLM")?;

    let base = prefs.llm_base_url.trim().trim_end_matches('/');

    let raw_content = match prefs.llm_provider {
        LlmProvider::Ollama => {
            let url = if base.ends_with("/api/chat") {
                base.to_string()
            } else {
                format!("{base}/api/chat")
            };

            let body = serde_json::json!({
                "model": prefs.llm_model,
                "stream": false,
                "format": "json",
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            });

            let resp = client
                .post(&url)
                .json(&body)
                .send()
                .await
                .with_context(|| format!("Falha ao conectar ao Ollama em {url}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                anyhow::bail!("Ollama HTTP {status}: {err_body}");
            }
            let json: serde_json::Value = resp
                .json()
                .await
                .context("Resposta Ollama não é JSON válido")?;
            json["message"]["content"]
                .as_str()
                .context("Resposta Ollama sem campo message.content")?
                .to_string()
        }
        LlmProvider::OpenAICompatible => {
            let url = if base.ends_with("/chat/completions") {
                base.to_string()
            } else if base.ends_with("/v1") {
                format!("{base}/chat/completions")
            } else {
                format!("{base}/v1/chat/completions")
            };

            let body = serde_json::json!({
                "model": prefs.llm_model,
                "temperature": 0.1,
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            });

            let mut req = client.post(&url).json(&body);
            if !prefs.llm_api_key.trim().is_empty() {
                req = req.bearer_auth(prefs.llm_api_key.trim());
            }

            let resp = req
                .send()
                .await
                .with_context(|| format!("Falha ao conectar à API OpenAI-compatible em {url}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                anyhow::bail!("OpenAI-compatible HTTP {status}: {err_body}");
            }
            let json: serde_json::Value = resp
                .json()
                .await
                .context("Resposta OpenAI-compatible não é JSON válido")?;
            json["choices"][0]["message"]["content"]
                .as_str()
                .context("Resposta OpenAI sem choices[0].message.content")?
                .to_string()
        }
    };

    let parsed = parse_llm_tasks_json(&raw_content)?;
    info!("LLM retornou {} tarefa(s)", parsed.len());

    let mut out = Vec::new();
    for item in parsed {
        let task = item.description.trim().to_string();
        if task.is_empty() {
            continue;
        }
        let id_hint = item.participant_id.as_ref().and_then(|v| match v {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        let speaker_id =
            state.find_speaker_by_id_or_name(id_hint.as_deref(), &item.participant_name);
        let deadline = item
            .deadline
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("null"));
        let source_quote = item
            .source_quote
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty() && !q.eq_ignore_ascii_case("null"));
        let ts = source_quote
            .as_deref()
            .and_then(|q| match_quote_timestamp(&turns, q));

        out.push(NewActionItem {
            speaker_id,
            task,
            deadline,
            source_timestamp_secs: ts,
            source_quote,
        });
    }

    Ok(out)
}

fn build_llm_system_prompt() -> &'static str {
    r#"Você é um especialista em análise de atas de reunião em Português e Inglês.
Sua tarefa é extrair TODOS os Action Items (tarefas, compromissos, delegações aceitas e entregas combinadas) a partir da transcrição consolidada.

Regras obrigatórias:
1. Capture compromissos explícitos em 1ª pessoa ("Eu vou mandar o relatório amanhã", "Fico responsável pelo deploy", "I'll update the docs by Friday").
2. Capture delegações aceitas no turno seguinte: se o Participante A pedir/perguntar algo com ação e o Participante B aceitar/confirmar no turno seguinte, atribua a tarefa ao Participante B com descrição clara e objetiva.
3. Capture prazos (ex: "amanhã", "até sexta", "EOD", "by Friday") e inclua a citação original curta em `source_quote`.
4. Use exatamente os `participant_id` e `participant_name` fornecidos na lista de participantes (ou `"unrecognized"` / `"Não reconhecido"` caso não seja possível identificar).
5. Responda ESTRITAMENTE em JSON válido no esquema:
{"tasks": [{"participant_id": "0", "participant_name": "Nome", "description": "Descrição concisa da tarefa", "deadline": "Prazo ou null", "source_quote": "Trecho literal da fala"}]}

Exemplos (few-shot):
Exemplo 1 (Compromisso explícito):
Entrada:
[01:10] João: Bom dia! Eu vou enviar o relatório financeiro até sexta.
Saída:
{"tasks": [{"participant_id": "0", "participant_name": "João", "description": "Enviar o relatório financeiro", "deadline": "Até sexta", "source_quote": "Eu vou enviar o relatório financeiro até sexta."}]}

Exemplo 2 (Delegação aceita no turno seguinte):
Entrada:
[04:12] Maria: Carlos, você consegue revisar o PR de autenticação hoje?
[04:18] Carlos: Sim, pode deixar comigo!
Saída:
{"tasks": [{"participant_id": "1", "participant_name": "Carlos", "description": "Revisar o PR de autenticação", "deadline": "Hoje", "source_quote": "Carlos, você consegue revisar o PR de autenticação hoje? / Sim, pode deixar comigo!"}]}"#
}

/// Resilient JSON parser that extracts a JSON payload even if surrounded by
/// markdown fences or explanatory prose from an LLM.
fn parse_llm_tasks_json(raw: &str) -> Result<Vec<LlmTaskItem>> {
    let candidates = extract_json_candidates(raw);
    let mut last_err = None;
    for candidate in candidates {
        match serde_json::from_str::<LlmTasksEnvelope>(&candidate) {
            Ok(env) => return Ok(env.tasks),
            Err(err) => last_err = Some(err),
        }
        if let Ok(items) = serde_json::from_str::<Vec<LlmTaskItem>>(&candidate) {
            return Ok(items);
        }
    }

    match last_err {
        Some(err) => Err(anyhow::anyhow!(
            "JSON retornado pelo LLM é inválido: {err} (trecho: {})",
            raw.chars().take(180).collect::<String>()
        )),
        None => anyhow::bail!("Nenhum bloco JSON encontrado na resposta do LLM"),
    }
}

fn extract_json_candidates(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return out;
    }

    // 1. Strip markdown fences if present
    let stripped = if let Some(rest) = trimmed.strip_prefix("```json") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else {
        trimmed
    };
    out.push(stripped.to_string());

    // 2. Balanced brace extraction from the raw string
    let mut depth = 0usize;
    let mut start_idx = None;
    let mut in_string = false;
    let mut escaped = false;
    for (idx, ch) in raw.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    start_idx = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(s) = start_idx {
                            out.push(raw[s..=idx].to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    out
}

fn match_quote_timestamp(turns: &[ConsolidatedTurn], quote: &str) -> Option<f64> {
    let needle = quote.trim().to_lowercase();
    if needle.len() < 5 {
        return None;
    }
    let snippet: String = needle.chars().take(36).collect();
    for t in turns {
        let hay = t.text.to_lowercase();
        if hay.contains(&snippet) || needle.contains(&hay) {
            return Some(t.start_secs);
        }
    }
    None
}

/// Offline semantic rule-based extractor (Layer 2 fallback) supporting Portuguese and
/// English, including first-person commitments, 2nd/3rd-person delegations,
/// adjacent-turn request + confirmation resolution, and deadline extraction.
#[cfg_attr(not(test), allow(dead_code))]
pub fn extract_tasks_heuristic(state: &SessionState) -> Vec<NewActionItem> {
    extract_tasks_heuristic_with_lang(state, "auto")
}

/// Language-aware wrapper over the offline semantic rule-based extractor.
pub fn extract_tasks_heuristic_with_lang(
    state: &SessionState,
    _language_pref: &str,
) -> Vec<NewActionItem> {
    let turns = state.consolidate_turns();
    if turns.is_empty() {
        return Vec::new();
    }

    let mut extracted: Vec<NewActionItem> = Vec::new();
    let mut seen_normalized: Vec<String> = Vec::new();
    let mut consumed_sentences: Vec<(usize, usize)> = Vec::new();

    // Pass 1: Adjacent-turn delegation + confirmation resolution
    // Ex: Turn i (Maria): "Carlos, você consegue revisar o PR?"
    //     Turn i+1 (Carlos): "Sim, pode deixar comigo."
    for i in 0..turns.len().saturating_sub(1) {
        let req_turn = &turns[i];
        let resp_turn = &turns[i + 1];
        if req_turn.speaker_id == resp_turn.speaker_id {
            continue;
        }

        let req_sentences = split_sentences(&req_turn.text);
        let resp_sentences = split_sentences(&resp_turn.text);
        if req_sentences.is_empty() || resp_sentences.is_empty() {
            continue;
        }

        // Look at the trailing request/question sentence of turn i
        let req_idx = req_sentences.len() - 1;
        let req_sent = req_sentences[req_idx];
        let req_lower = req_sent.to_lowercase();

        if !is_request_or_delegation_sentence(&req_lower) {
            continue;
        }

        let first_resp = resp_sentences[0];
        let first_resp_lower = first_resp.to_lowercase();
        if !is_pure_or_leading_confirmation(&first_resp_lower, resp_sentences.len() == 1) {
            continue;
        }

        // Check if turn i addressed a specific named participant; if so, prefer matching that
        // participant, otherwise assign directly to the confirming responder `resp_turn.speaker_id`.
        let addressed = find_named_participant(state, &req_lower);
        let target_speaker = match addressed {
            Some(pid) if SpeakerId::Known(pid) == resp_turn.speaker_id => resp_turn.speaker_id,
            None => resp_turn.speaker_id,
            Some(_) => resp_turn.speaker_id,
        };

        let deadline = extract_deadline(&req_lower).or_else(|| extract_deadline(&first_resp_lower));
        let action_desc = normalize_delegated_action_phrase(req_sent, state);
        if action_desc.len() < 6 {
            continue;
        }

        let quote = format!(
            "{}: \"{}\" → {}: \"{}\"",
            req_turn.speaker_name, req_sent, resp_turn.speaker_name, first_resp
        );

        push_unique_task(
            &mut extracted,
            &mut seen_normalized,
            NewActionItem {
                speaker_id: target_speaker,
                task: action_desc,
                deadline,
                source_timestamp_secs: Some(req_turn.start_secs),
                source_quote: Some(quote),
            },
        );

        consumed_sentences.push((i, req_idx));
        if is_confirmation_only(&first_resp_lower) {
            consumed_sentences.push((i + 1, 0));
        }
    }

    // Pass 2: Sentence-level commitments & direct 2nd/3rd-person assignments
    for (turn_idx, turn) in turns.iter().enumerate() {
        let sentences = split_sentences(&turn.text);
        for (sent_idx, sentence) in sentences.iter().enumerate() {
            if consumed_sentences.contains(&(turn_idx, sent_idx)) {
                continue;
            }
            if sentence.len() < 8 {
                continue;
            }
            let lower = sentence.to_lowercase();

            let is_self = has_self_commitment_marker(&lower);
            let is_delegation = has_delegation_marker(&lower);

            if !is_self && !is_delegation {
                continue;
            }

            let mut target_speaker = turn.speaker_id;
            if is_delegation || !is_self {
                if let Some(pid) = find_named_participant(state, &lower) {
                    target_speaker = SpeakerId::Known(pid);
                }
            }

            let deadline = extract_deadline(&lower);
            let task_text = clean_task_sentence(sentence);
            if task_text.len() < 6 {
                continue;
            }

            push_unique_task(
                &mut extracted,
                &mut seen_normalized,
                NewActionItem {
                    speaker_id: target_speaker,
                    task: task_text,
                    deadline,
                    source_timestamp_secs: Some(turn.start_secs),
                    source_quote: Some(sentence.to_string()),
                },
            );
        }
    }

    extracted
}

fn push_unique_task(
    out: &mut Vec<NewActionItem>,
    seen: &mut Vec<String>,
    item: NewActionItem,
) {
    let key = format!("{:?}::{}", item.speaker_id, item.task.to_lowercase());
    if seen.iter().any(|k| k == &key) {
        return;
    }
    seen.push(key);
    out.push(item);
}

fn split_sentences(text: &str) -> Vec<&str> {
    text.split(['.', '!', '?', ';', '\n'])
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect()
}

fn has_self_commitment_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        // Portuguese (1st person future / intention / obligation)
        "eu vou ",
        "vou ",
        "irei ",
        "fico de ",
        "fico responsável",
        "fico responsavel",
        "fica comigo",
        "ficou comigo",
        "deixa comigo",
        "pode deixar que eu",
        "pode deixar comigo",
        "eu faço",
        "eu faco",
        "eu cuido",
        "cuido disso",
        "eu assumo",
        "me comprometo",
        "preciso ",
        "eu preciso ",
        "tenho que ",
        "eu tenho que ",
        "devo ",
        "eu devo ",
        "eu mando",
        "eu envio",
        "eu reviso",
        "eu preparo",
        "eu atualizo",
        // English
        "i will ",
        "i'll ",
        "i need to ",
        "i have to ",
        "i'm going to ",
        "i am going to ",
        "let me ",
        "i can handle",
        "i'll take care",
        "i will take care",
        "i'm on it",
        "i am on it",
        "action item:",
        "action item ",
        "todo:",
    ];
    MARKERS.iter().any(|pat| lower.contains(pat))
}

fn has_delegation_marker(lower: &str) -> bool {
    const MARKERS: &[&str] = &[
        // Portuguese (2nd/3rd person)
        "você pode ",
        "voce pode ",
        "você consegue ",
        "voce consegue ",
        "poderia ",
        "conseguiria ",
        "fica responsável",
        "fica responsavel",
        "ficou responsável",
        "ficou responsavel",
        "ficou de ",
        "vai ficar com",
        "fica com ",
        "vai cuidar",
        "vai fazer",
        "vai enviar",
        "vai mandar",
        "vai revisar",
        "precisa ",
        "tem que ",
        "atribuído a",
        "atribuido a",
        "para você ",
        "pra você ",
        "pra voce ",
        "por favor,",
        // English
        "can you ",
        "could you ",
        "would you ",
        "please ",
        "is responsible for",
        "assigned to ",
        "needs to ",
        "will handle ",
        "will take care",
        "follow up on ",
    ];
    MARKERS.iter().any(|pat| lower.contains(pat))
}

fn is_request_or_delegation_sentence(lower: &str) -> bool {
    has_delegation_marker(lower)
        || lower.contains("dá pra ")
        || lower.contains("da pra ")
        || lower.contains("consegue ")
        || lower.contains("pode ")
        || lower.contains("will you ")
}

fn is_confirmation_only(lower: &str) -> bool {
    const PURE_CONFIRMATIONS: &[&str] = &[
        "sim",
        "com certeza",
        "pode deixar",
        "pode deixar comigo",
        "deixa comigo",
        "fechado",
        "combinado",
        "faço sim",
        "faco sim",
        "claro",
        "beleza",
        "pode ser",
        "tá bom",
        "ta bom",
        "ok",
        "sure",
        "yes",
        "of course",
        "definitely",
        "i'll do it",
        "i will do it",
        "will do",
        "on it",
        "i'm on it",
        "got it",
        "sounds good",
    ];
    let normalized = lower.trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace());
    PURE_CONFIRMATIONS.iter().any(|&c| {
        normalized == c
            || normalized.starts_with(&format!("{c},"))
            || normalized.starts_with(&format!("{c} "))
    }) && !has_distinct_other_action(lower)
}

fn has_distinct_other_action(lower: &str) -> bool {
    // Distinguish a pure acceptance ("Sim, pode deixar comigo", "Sure, I'll do it")
    // from a turn that introduces its own completely separate deliverable
    // ("Sure, I'll update the deployment checklist by Friday").
    let self_action_verbs = [
        "i'll update",
        "i'll send",
        "i'll prepare",
        "i'll create",
        "i'll write",
        "i'll deploy",
        "i'll fix",
        "i'll check",
        "i will update",
        "i will send",
        "eu vou enviar",
        "eu vou mandar",
        "eu vou preparar",
        "eu vou atualizar",
        "vou atualizar",
        "vou preparar",
        "vou criar",
    ];
    self_action_verbs.iter().any(|v| lower.contains(v))
}

fn is_pure_or_leading_confirmation(lower: &str, _is_single_sentence: bool) -> bool {
    is_confirmation_only(lower)
}

fn find_named_participant(state: &SessionState, lower: &str) -> Option<u32> {
    for p in &state.participants {
        let name_lower = p.display_name.to_lowercase();
        let first_name = name_lower.split_whitespace().next().unwrap_or("");
        if (!name_lower.is_empty() && lower.contains(&name_lower))
            || (first_name.len() >= 3 && contains_word(lower, first_name))
        {
            return Some(p.id);
        }
    }
    None
}

fn normalize_delegated_action_phrase(sentence: &str, state: &SessionState) -> String {
    let mut s = sentence.trim().to_string();

    // Strip leading participant name like "Carlos, " or "Maria: "
    for p in &state.participants {
        let lower = s.to_lowercase();
        for candidate in [
            p.display_name.to_lowercase(),
            p.display_name
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_lowercase(),
        ] {
            if candidate.len() >= 3 && lower.starts_with(&candidate) {
                let rest = s[candidate.len()..]
                    .trim_start_matches(|c: char| c == ',' || c == ':' || c.is_whitespace());
                if !rest.is_empty() {
                    s = rest.to_string();
                }
                break;
            }
        }
    }

    let request_prefixes = [
        "você consegue ",
        "voce consegue ",
        "você pode ",
        "voce pode ",
        "você poderia ",
        "voce poderia ",
        "poderia ",
        "conseguiria ",
        "dá pra ",
        "da pra ",
        "can you ",
        "could you ",
        "would you ",
        "will you ",
        "please ",
    ];

    let lower = s.to_lowercase();
    for prefix in request_prefixes {
        if lower.starts_with(prefix) {
            s = s[prefix.len()..].trim().to_string();
            break;
        }
    }

    clean_task_sentence(&s)
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_alphanumeric())
        .any(|token| token == word)
}

fn extract_deadline(lower: &str) -> Option<String> {
    let patterns = [
        ("até o final do dia", "Até o final do dia"),
        ("até o fim do dia", "Até o fim do dia"),
        ("até sexta-feira", "Até sexta-feira"),
        ("até sexta", "Até sexta"),
        ("até quinta-feira", "Até quinta-feira"),
        ("até quinta", "Até quinta"),
        ("até quarta-feira", "Até quarta-feira"),
        ("até quarta", "Até quarta"),
        ("até terça-feira", "Até terça-feira"),
        ("até terça", "Até terça"),
        ("até segunda-feira", "Até segunda-feira"),
        ("até segunda", "Até segunda"),
        ("até amanhã", "Até amanhã"),
        ("amanhã", "Amanhã"),
        ("hoje ainda", "Hoje"),
        ("hoje", "Hoje"),
        ("essa semana", "Esta semana"),
        ("esta semana", "Esta semana"),
        ("próxima semana", "Próxima semana"),
        ("semana que vem", "Semana que vem"),
        ("by end of day", "End of day"),
        ("by eod", "By EOD"),
        ("eod", "EOD"),
        ("by friday", "By Friday"),
        ("by thursday", "By Thursday"),
        ("by wednesday", "By Wednesday"),
        ("by tuesday", "By Tuesday"),
        ("by monday", "By Monday"),
        ("tomorrow", "Tomorrow"),
        ("next week", "Next week"),
        ("this week", "This week"),
        ("today", "Today"),
    ];

    for (needle, label) in patterns {
        if contains_phrase(lower, needle) {
            return Some(label.to_string());
        }
    }
    None
}

fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    if phrase.contains(' ') {
        haystack.contains(phrase)
    } else {
        contains_word(haystack, phrase)
    }
}

fn clean_task_sentence(sentence: &str) -> String {
    let trimmed = sentence
        .trim()
        .trim_matches(|c: char| c == ',' || c == '-' || c == '?');
    let mut chars = trimmed.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_extracts_pt_and_en_tasks_with_deadlines_and_delegation() {
        let mut state = SessionState::new();
        state.ensure_participant(0);
        state.rename_participant(0, "Carlos".to_string());
        state.ensure_participant(1);
        state.rename_participant(1, "Ana".to_string());

        state.push_segment(
            12.0,
            18.0,
            SpeakerId::Known(0),
            0.91,
            None,
            "Bom dia pessoal. Eu vou enviar o relatório financeiro até sexta.".to_string(),
        );
        state.push_segment(
            20.0,
            26.0,
            SpeakerId::Known(0),
            0.89,
            None,
            "Ana, você pode revisar o contrato amanhã?".to_string(),
        );
        state.push_segment(
            30.0,
            35.0,
            SpeakerId::Known(1),
            0.87,
            None,
            "Sure, I'll update the deployment checklist by Friday.".to_string(),
        );

        let items = extract_tasks_heuristic(&state);
        assert_eq!(items.len(), 3);

        assert_eq!(items[0].speaker_id, SpeakerId::Known(0));
        assert!(items[0].task.contains("enviar o relatório financeiro"));
        assert_eq!(items[0].deadline.as_deref(), Some("Até sexta"));

        assert_eq!(items[1].speaker_id, SpeakerId::Known(1));
        assert!(items[1].task.contains("revisar o contrato"));
        assert_eq!(items[1].deadline.as_deref(), Some("Amanhã"));

        assert_eq!(items[2].speaker_id, SpeakerId::Known(1));
        assert!(items[2].task.contains("update the deployment checklist"));
        assert_eq!(items[2].deadline.as_deref(), Some("By Friday"));
    }

    #[test]
    fn heuristic_resolves_adjacent_turn_delegation_acceptance() {
        let mut state = SessionState::new();
        state.ensure_participant(0);
        state.rename_participant(0, "Maria".to_string());
        state.ensure_participant(1);
        state.rename_participant(1, "Carlos".to_string());

        state.push_segment(
            10.0,
            13.0,
            SpeakerId::Known(0),
            0.92,
            None,
            "Bom dia.".to_string(),
        );
        state.push_segment(
            13.5,
            17.0,
            SpeakerId::Known(0),
            0.93,
            None,
            "Carlos, você consegue revisar o PR até amanhã?".to_string(),
        );
        state.push_segment(
            18.0,
            20.0,
            SpeakerId::Known(1),
            0.90,
            None,
            "Sim, pode deixar comigo!".to_string(),
        );

        let items = extract_tasks_heuristic(&state);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].speaker_id, SpeakerId::Known(1));
        assert_eq!(items[0].task, "Revisar o PR até amanhã");
        assert_eq!(items[0].deadline.as_deref(), Some("Até amanhã"));
        assert!(items[0].source_quote.is_some());
    }

    #[test]
    fn resilient_json_parser_extracts_embedded_tasks_payload() {
        let raw = "Claro! Aqui está o JSON extraído:\n```json\n{\n  \"tasks\": [\n    {\n      \"participant_id\": \"1\",\n      \"participant_name\": \"Carlos\",\n      \"description\": \"Revisar o PR\",\n      \"deadline\": \"Hoje\",\n      \"source_quote\": \"Pode deixar comigo\"\n    }\n  ]\n}\n```\nEspero ter ajudado.";
        let parsed = parse_llm_tasks_json(raw).expect("should parse embedded JSON");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].participant_name, "Carlos");
        assert_eq!(parsed[0].description, "Revisar o PR");
        assert_eq!(parsed[0].deadline.as_deref(), Some("Hoje"));
    }
}
