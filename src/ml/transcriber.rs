use anyhow::{Context, Result};
use std::path::Path;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

use crate::audio::TARGET_SAMPLE_RATE;

pub const AUTO_LANG_DETECT_MIN_SAMPLES: usize = TARGET_SAMPLE_RATE as usize * 3; // 3.0s minimum window

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LanguageDecodePlan {
    /// Force an explicit Whisper language code (`set_detect_language(false)`).
    ForceExplicit(String),
    /// Chunk is already `>= 3.0s`: run auto-detection during decoding and cache the detected language.
    AutoDetectCurrentChunk,
    /// Accumulated audio just crossed `3.0s`: run language detection on the `>= 3.0s` buffer first,
    /// cache the result, then decode the current chunk explicitly.
    DetectFromAccumulatedProbe,
    /// First chunk(s) totaling `< 3.0s` before enough context exists: decode conservatively while
    /// buffering until `>= 3.0s` is reached for auto-detection.
    BufferUntilMinWindow,
}

/// Normalizes user preference language labels (`"auto"`, `"pt-BR"`, `"en-US"`) to Whisper ISO codes.
pub fn normalize_whisper_language_code(pref_lang: &str) -> Option<String> {
    let lower = pref_lang.trim().to_lowercase();
    if lower.is_empty() || lower == "auto" {
        None
    } else if lower == "pt" || lower == "pt-br" || lower == "pt_br" || lower == "portuguese" {
        Some("pt".to_string())
    } else if lower == "en" || lower == "en-us" || lower == "en_us" || lower == "english" {
        Some("en".to_string())
    } else {
        Some(lower)
    }
}

pub fn resolve_language_decode_plan(
    pref_lang: &str,
    chunk_samples: usize,
    accumulated_probe_samples: usize,
    cached_auto_lang: Option<&str>,
) -> LanguageDecodePlan {
    if let Some(code) = normalize_whisper_language_code(pref_lang) {
        return LanguageDecodePlan::ForceExplicit(code);
    }
    if chunk_samples >= AUTO_LANG_DETECT_MIN_SAMPLES {
        return LanguageDecodePlan::AutoDetectCurrentChunk;
    }
    if let Some(cached) = cached_auto_lang {
        return LanguageDecodePlan::ForceExplicit(cached.to_string());
    }
    if accumulated_probe_samples + chunk_samples >= AUTO_LANG_DETECT_MIN_SAMPLES {
        return LanguageDecodePlan::DetectFromAccumulatedProbe;
    }
    LanguageDecodePlan::BufferUntilMinWindow
}

#[derive(Debug, Clone, PartialEq)]
pub struct WordTimestamp {
    pub text: String,
    pub start_secs: f64,
    pub end_secs: f64,
}

#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

/// Speech-to-text wrapper around `whisper-rs` (`whisper.cpp`).
pub struct WhisperTranscriber {
    ctx: WhisperContext,
    state: WhisperState,
    language: String,
    detected_auto_language: Option<String>,
    auto_probe_buffer: Vec<f32>,
}

impl WhisperTranscriber {
    pub fn load(model_path: &Path, language: &str) -> Result<Self> {
        let path_str = model_path
            .to_str()
            .context("Caminho do modelo Whisper contém caracteres não-UTF8")?;
        let ctx = WhisperContext::new_with_params(path_str, WhisperContextParameters::default())
            .map_err(|e| anyhow::anyhow!("Falha ao carregar modelo Whisper ({path_str}): {e:?}"))?;
        let state = ctx
            .create_state()
            .map_err(|e| anyhow::anyhow!("Falha ao criar estado do Whisper: {e:?}"))?;

        Ok(Self {
            ctx,
            state,
            language: language.to_string(),
            detected_auto_language: None,
            auto_probe_buffer: Vec::new(),
        })
    }

    pub fn set_language(&mut self, language: &str) {
        if self.language != language {
            self.language = language.to_string();
            self.detected_auto_language = None;
            self.auto_probe_buffer.clear();
        }
    }

    pub fn reset_session(&mut self) {
        self.detected_auto_language = None;
        self.auto_probe_buffer.clear();
    }

    /// Transcribes `samples_16k` (16 kHz, Mono, f32) and returns cleaned text.
    /// Returns `Ok(None)` if Whisper produced only silence/hallucination markers.
    #[allow(dead_code)]
    pub fn transcribe(&mut self, samples_16k: &[f32]) -> Result<Option<String>> {
        Ok(self.transcribe_with_words(samples_16k)?.map(|o| o.text))
    }

    fn detect_language_from_probe(&mut self) -> Option<String> {
        if self.auto_probe_buffer.len() < AUTO_LANG_DETECT_MIN_SAMPLES {
            return None;
        }
        let mut params = Self::base_full_params();
        params.set_detect_language(true);
        params.set_language(None);
        if self.state.full(params, &self.auto_probe_buffer).is_ok() {
            let lang_id = self.state.full_lang_id_from_state();
            if let Some(code) = whisper_rs::get_lang_str(lang_id) {
                return Some(code.to_string());
            }
        }
        None
    }

    fn base_full_params() -> FullParams<'static, 'static> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6) as i32)
            .unwrap_or(4);
        params.set_n_threads(threads);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_token_timestamps(true);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_no_context(true);
        params
    }

    /// Transcribes `samples_16k` with word-level timestamps relative to the start
    /// of the slice (`0.0 .. samples_16k.len() / 16000.0`).
    pub fn transcribe_with_words(
        &mut self,
        samples_16k: &[f32],
    ) -> Result<Option<TranscriptionOutput>> {
        if samples_16k.is_empty() {
            return Ok(None);
        }

        let actual_duration_secs = samples_16k.len() as f64 / TARGET_SAMPLE_RATE as f64;

        let plan = resolve_language_decode_plan(
            &self.language,
            samples_16k.len(),
            self.auto_probe_buffer.len(),
            self.detected_auto_language.as_deref(),
        );

        let mut explicit_lang_to_apply: Option<String> = None;
        let mut should_capture_auto_lang = false;

        match plan {
            LanguageDecodePlan::ForceExplicit(code) => {
                explicit_lang_to_apply = Some(code);
            }
            LanguageDecodePlan::AutoDetectCurrentChunk => {
                should_capture_auto_lang = true;
            }
            LanguageDecodePlan::DetectFromAccumulatedProbe => {
                self.auto_probe_buffer.extend_from_slice(samples_16k);
                if let Some(detected) = self.detect_language_from_probe() {
                    self.detected_auto_language = Some(detected.clone());
                    explicit_lang_to_apply = Some(detected);
                    self.auto_probe_buffer.clear();
                } else {
                    should_capture_auto_lang = true;
                }
            }
            LanguageDecodePlan::BufferUntilMinWindow => {
                if self.auto_probe_buffer.len() < AUTO_LANG_DETECT_MIN_SAMPLES {
                    self.auto_probe_buffer.extend_from_slice(samples_16k);
                }
            }
        }

        // whisper.cpp expects >= 1.0 second (16,000 samples) for reliable inference
        let min_samples = TARGET_SAMPLE_RATE as usize + 800;
        let padded_buf;
        let audio_slice = if samples_16k.len() < min_samples {
            let mut buf = Vec::with_capacity(min_samples);
            buf.extend_from_slice(samples_16k);
            buf.resize(min_samples, 0.0);
            padded_buf = buf;
            padded_buf.as_slice()
        } else {
            samples_16k
        };

        let mut params = Self::base_full_params();
        params.set_detect_language(false);
        if let Some(ref lang_code) = explicit_lang_to_apply {
            params.set_language(Some(lang_code.as_str()));
        } else {
            params.set_language(None);
        }

        self.state
            .full(params, audio_slice)
            .map_err(|e| anyhow::anyhow!("Erro na inferência Whisper: {e:?}"))?;

        if should_capture_auto_lang {
            let lang_id = self.state.full_lang_id_from_state();
            if let Some(code) = whisper_rs::get_lang_str(lang_id) {
                self.detected_auto_language = Some(code.to_string());
                self.auto_probe_buffer.clear();
            }
        }

        let eot_id = self.ctx.token_eot();
        let mut text = String::new();
        let mut raw_tokens: Vec<(String, f64, f64)> = Vec::new();

        for segment in self.state.as_iter() {
            let seg_t0 = (segment.start_timestamp().max(0) as f64 * 0.01).min(actual_duration_secs);
            let seg_t1 = (segment.end_timestamp().max(0) as f64 * 0.01)
                .clamp(seg_t0, actual_duration_secs);

            if let Ok(seg_str) = segment.to_str_lossy() {
                let trimmed = seg_str.trim();
                if !trimmed.is_empty() {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(trimmed);
                }
            }

            let mut seg_tokens: Vec<(String, f64, f64)> = Vec::new();
            let n_tokens = segment.n_tokens();
            for i in 0..n_tokens {
                if let Some(tok) = segment.get_token(i) {
                    if tok.token_id() >= eot_id {
                        continue;
                    }
                    if let Ok(tok_cow) = tok.to_str_lossy() {
                        let tok_str = tok_cow.as_ref();
                        if tok_str.is_empty()
                            || (tok_str.starts_with("[_") && tok_str.ends_with(']'))
                        {
                            continue;
                        }
                        let data = tok.token_data();
                        let t0 = (data.t0.max(0) as f64 * 0.01).clamp(0.0, actual_duration_secs);
                        let t1 = (data.t1.max(0) as f64 * 0.01).clamp(t0, actual_duration_secs);
                        seg_tokens.push((tok_str.to_string(), t0, t1));
                    }
                }
            }

            normalize_segment_token_times(&mut seg_tokens, seg_t0, seg_t1);
            raw_tokens.extend(seg_tokens);
        }

        let cleaned = clean_whisper_text(&text);
        if cleaned.is_empty() {
            return Ok(None);
        }

        let words = assemble_words_from_tokens(&raw_tokens);
        Ok(Some(TranscriptionOutput {
            text: cleaned,
            words,
        }))
    }
}

/// Ensures tokens inside a Whisper segment have monotonic timestamps even when
/// greedy decoding yields zeroed token-level bounds.
fn normalize_segment_token_times(
    tokens: &mut [(String, f64, f64)],
    seg_t0: f64,
    seg_t1: f64,
) {
    if tokens.is_empty() {
        return;
    }
    let has_valid_spread = tokens.iter().any(|(_, t0, t1)| *t1 > *t0 + 0.01);
    if has_valid_spread {
        return;
    }

    let span = (seg_t1 - seg_t0).max(0.05);
    let total_chars: usize = tokens.iter().map(|(s, _, _)| s.chars().count().max(1)).sum();
    let mut cursor = seg_t0;
    for (s, t0, t1) in tokens.iter_mut() {
        let frac = s.chars().count().max(1) as f64 / total_chars.max(1) as f64;
        let dur = span * frac;
        *t0 = cursor;
        *t1 = cursor + dur;
        cursor = *t1;
    }
}

/// Groups Whisper subword tokens into complete words with start/end timestamps.
pub fn assemble_words_from_tokens(tokens: &[(String, f64, f64)]) -> Vec<WordTimestamp> {
    let mut words: Vec<WordTimestamp> = Vec::new();
    for (raw, t0, t1) in tokens {
        let starts_new_word = raw.starts_with(char::is_whitespace);
        let piece = raw.trim();
        if piece.is_empty() {
            continue;
        }
        let is_punct_only = piece.chars().all(|c| c.is_ascii_punctuation());
        if words.is_empty() || (starts_new_word && !is_punct_only) {
            words.push(WordTimestamp {
                text: piece.to_string(),
                start_secs: *t0,
                end_secs: (*t1).max(*t0),
            });
        } else if let Some(last) = words.last_mut() {
            last.text.push_str(piece);
            last.end_secs = last.end_secs.max(*t1);
        }
    }
    words
}

/// Splits `words` at the exact word boundary closest to `split_rel_secs` so no word
/// is ever broken across a speaker change inflection point.
/// Returns `Some((left_text, right_text, boundary_rel_secs))` if both sides are non-empty.
pub fn split_words_at_boundary(
    words: &[WordTimestamp],
    split_rel_secs: f64,
    total_duration_secs: f64,
) -> Option<(String, String, f64)> {
    if words.len() < 2 {
        return None;
    }

    let mut split_idx = None;
    for (i, w) in words.iter().enumerate() {
        let mid = 0.5 * (w.start_secs + w.end_secs);
        if mid >= split_rel_secs {
            split_idx = Some(i);
            break;
        }
    }

    let idx = split_idx?;
    if idx == 0 || idx >= words.len() {
        return None;
    }

    let left_text = clean_whisper_text(
        &words[..idx]
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    );
    let right_text = clean_whisper_text(
        &words[idx..]
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    );

    if left_text.is_empty() || right_text.is_empty() {
        return None;
    }

    let boundary = 0.5 * (words[idx - 1].end_secs + words[idx].start_secs);
    let boundary = boundary.clamp(0.10, (total_duration_secs - 0.10).max(0.10));

    Some((left_text, right_text, boundary))
}

fn clean_whisper_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let lower = trimmed.to_lowercase();
    let hallucinations = [
        "[blank_audio]",
        "[music]",
        "[música]",
        "(music)",
        "(música)",
        "[silence]",
        "[silêncio]",
        "[applause]",
        "[laughter]",
        "...",
    ];
    if hallucinations.contains(&lower.as_str()) {
        return String::new();
    }

    // Filter bracketed-only annotations such as `[inaudible]`
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
    {
        return String::new();
    }

    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_whisper_hallucinations() {
        assert_eq!(clean_whisper_text("  [BLANK_AUDIO]  "), "");
        assert_eq!(clean_whisper_text("(música)"), "");
        assert_eq!(clean_whisper_text("Bom dia, pessoal."), "Bom dia, pessoal.");
    }

    #[test]
    fn assembles_subword_tokens_and_splits_at_exact_word_boundary() {
        let tokens = vec![
            (" Eu".to_string(), 0.10, 0.30),
            (" vou".to_string(), 0.30, 0.60),
            (" en".to_string(), 0.60, 0.80),
            ("viar".to_string(), 0.80, 1.05),
            (".".to_string(), 1.05, 1.10),
            (" Pode".to_string(), 1.15, 1.45),
            (" deixar".to_string(), 1.45, 1.85),
            ("!".to_string(), 1.85, 1.90),
        ];

        let words = assemble_words_from_tokens(&tokens);
        assert_eq!(words.len(), 5);
        assert_eq!(words[2].text, "enviar.");
        assert_eq!(words[3].text, "Pode");

        // Change point falls at 1.12s (between "enviar." and "Pode")
        let (left, right, boundary) =
            split_words_at_boundary(&words, 1.12, 2.0).expect("should split at word boundary");
        assert_eq!(left, "Eu vou enviar.");
        assert_eq!(right, "Pode deixar!");
        assert!((boundary - 1.125).abs() < 1e-6);

        // Even if change point falls slightly inside "enviar." (e.g. 0.95s, after midpoint 0.85s),
        // "enviar." stays intact on the left and is never cut mid-word.
        let (left2, right2, _) =
            split_words_at_boundary(&words, 0.95, 2.0).expect("should keep word intact");
        assert_eq!(left2, "Eu vou enviar.");
        assert_eq!(right2, "Pode deixar!");
    }

    #[test]
    fn explicit_language_disables_auto_detect_and_auto_waits_for_3s_window() {
        assert_eq!(
            resolve_language_decode_plan("pt-BR", 16_000, 0, None),
            LanguageDecodePlan::ForceExplicit("pt".to_string())
        );
        assert_eq!(
            resolve_language_decode_plan("en-US", 16_000, 0, None),
            LanguageDecodePlan::ForceExplicit("en".to_string())
        );
        // Short 1.8s chunk on auto without cached lang buffers until >= 3.0s (48,000 samples)
        assert_eq!(
            resolve_language_decode_plan("auto", 28_800, 0, None),
            LanguageDecodePlan::BufferUntilMinWindow
        );
        // Second 1.8s chunk crosses 3.0s -> detects from >= 3.0s accumulated probe
        assert_eq!(
            resolve_language_decode_plan("auto", 28_800, 28_800, None),
            LanguageDecodePlan::DetectFromAccumulatedProbe
        );
        // Once cached from a >= 3.0s window, short chunks reuse the locked language
        assert_eq!(
            resolve_language_decode_plan("auto", 20_000, 0, Some("pt")),
            LanguageDecodePlan::ForceExplicit("pt".to_string())
        );
        // Chunks already >= 3.0s run auto-detection directly
        assert_eq!(
            resolve_language_decode_plan("auto", 48_000, 0, None),
            LanguageDecodePlan::AutoDetectCurrentChunk
        );
    }
}
