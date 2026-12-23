use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const UNRECOGNIZED_LABEL: &str = "Não reconhecido";
pub const TURN_MERGE_MAX_GAP_SECS: f64 = 1.5;

const PARTICIPANT_PALETTE: [[u8; 3]; 10] = [
    [66, 165, 245],  // Blue
    [102, 187, 106], // Green
    [171, 71, 188],  // Purple
    [255, 167, 38],  // Orange
    [38, 198, 218],  // Cyan
    [236, 64, 122],  // Pink
    [126, 87, 194],  // Deep Purple
    [156, 204, 101], // Light Green
    [41, 182, 246],  // Light Blue
    [255, 112, 67],  // Deep Orange
];

/// Immutable speaker identifier used across transcript segments and action items.
/// Renaming a participant only updates `Participant::display_name`, so every
/// UI view and export reflects the new name immediately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeakerId {
    Known(u32),
    Unrecognized,
}

impl SpeakerId {
    pub fn is_unrecognized(self) -> bool {
        matches!(self, SpeakerId::Unrecognized)
    }
}

/// Converts a zero-based participant index into sequential labels:
/// 0 -> "Participante A", 1 -> "Participante B", ..., 25 -> "Participante Z",
/// 26 -> "Participante AA", etc.
pub fn sequential_participant_label(index: u32) -> String {
    let mut n = index;
    let mut suffix = Vec::new();
    loop {
        let rem = (n % 26) as u8;
        suffix.push((b'A' + rem) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    suffix.reverse();
    let code: String = suffix.into_iter().collect();
    format!("Participante {code}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Participant {
    pub id: u32,
    pub default_label: String,
    pub display_name: String,
    pub color: [u8; 3],
}

impl Participant {
    pub fn new(id: u32) -> Self {
        let default_label = sequential_participant_label(id);
        let color = PARTICIPANT_PALETTE[(id as usize) % PARTICIPANT_PALETTE.len()];
        Self {
            id,
            display_name: default_label.clone(),
            default_label,
            color,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum UnrecognizedReason {
    LowSimilarity(f32),
    OverlappingSpeech,
    LowCentroidMargin(f32),
    ShortOrNoisy,
    Manual,
}

impl UnrecognizedReason {
    pub fn short_label(self) -> String {
        match self {
            UnrecognizedReason::LowSimilarity(sim) => {
                format!("Baixa confiança ({:.0}%)", sim.clamp(0.0, 1.0) * 100.0)
            }
            UnrecognizedReason::OverlappingSpeech => "Fala sobreposta".to_string(),
            UnrecognizedReason::LowCentroidMargin(margin) => {
                format!("Ambiguidade ({:.0}% margem)", margin.clamp(0.0, 1.0) * 100.0)
            }
            UnrecognizedReason::ShortOrNoisy => "Trecho curto/ruidoso".to_string(),
            UnrecognizedReason::Manual => "Marcado manualmente".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: u64,
    pub start_secs: f64,
    pub end_secs: f64,
    pub speaker_id: SpeakerId,
    pub confidence: f32,
    pub unrecognized_reason: Option<UnrecognizedReason>,
    pub text: String,
    pub manually_reassigned: bool,
    pub auto_resolved_after_calibration: bool,
    #[serde(skip)]
    pub embedding: Option<Vec<f32>>,
}

impl TranscriptSegment {
    pub fn duration_secs(&self) -> f64 {
        (self.end_secs - self.start_secs).max(0.0)
    }

    pub fn formatted_timestamp(&self) -> String {
        format_mm_ss(self.start_secs)
    }

    pub fn formatted_time_range(&self) -> String {
        let start = format_mm_ss(self.start_secs);
        let end = format_mm_ss(self.end_secs);
        if end != start && self.end_secs > self.start_secs {
            format!("{start} – {end}")
        } else {
            start
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionItem {
    pub id: u64,
    pub speaker_id: SpeakerId,
    pub task: String,
    pub deadline: Option<String>,
    pub source_timestamp_secs: Option<f64>,
    pub source_quote: Option<String>,
    pub completed: bool,
}

#[derive(Debug, Clone)]
pub struct NewActionItem {
    pub speaker_id: SpeakerId,
    pub task: String,
    pub deadline: Option<String>,
    pub source_timestamp_secs: Option<f64>,
    pub source_quote: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ConsolidatedTurn {
    pub speaker_id: SpeakerId,
    pub speaker_name: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RecordingStatus {
    Idle,
    Recording { elapsed_secs: f64 },
    Paused { elapsed_secs: f64 },
    ProcessingFile { progress: f32, file_name: String },
    ExtractingTasks,
    Finished,
    Error(String),
}

impl RecordingStatus {
    pub fn is_live_active(&self) -> bool {
        matches!(
            self,
            RecordingStatus::Recording { .. } | RecordingStatus::Paused { .. }
        )
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            RecordingStatus::Recording { .. }
                | RecordingStatus::Paused { .. }
                | RecordingStatus::ProcessingFile { .. }
                | RecordingStatus::ExtractingTasks
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmProvider {
    Ollama,
    OpenAICompatible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WhisperModelChoice {
    Base,
    Small,
}

impl WhisperModelChoice {
    pub fn filename(self) -> &'static str {
        match self {
            WhisperModelChoice::Base => "ggml-base.bin",
            WhisperModelChoice::Small => "ggml-small.bin",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            WhisperModelChoice::Base => "Whisper Base (~142 MB)",
            WhisperModelChoice::Small => "Whisper Small (~466 MB)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppPreferences {
    /// Confiança de Reconhecimento: similaridade mínima para atribuir diretamente a um
    /// participante conhecido e atualizar seu centroide via EMA (padrão: 0.62).
    #[serde(alias = "similarity_threshold")]
    pub match_threshold: f32,
    /// Sensibilidade de Novo Participante: abaixo deste valor permite criar novo participante
    /// (desde que duração limpa >= `min_speaker_duration` e sem sobreposição). Entre este
    /// valor e `match_threshold` fica a Zona Cinzenta (padrão calibrado: 0.50).
    pub new_speaker_threshold: f32,
    /// Tempo Mínimo para Novo Participante em segundos (padrão: 1.8s).
    pub min_speaker_duration: f32,
    pub overlap_margin: f32,
    pub vad_threshold: f32,
    pub whisper_language: String,
    pub whisper_model: WhisperModelChoice,
    pub llm_enabled: bool,
    pub llm_provider: LlmProvider,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_api_key: String,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            match_threshold: 0.62,
            new_speaker_threshold: 0.50,
            min_speaker_duration: 1.8,
            overlap_margin: 0.08,
            vad_threshold: 0.50,
            whisper_language: "auto".to_string(),
            whisper_model: WhisperModelChoice::Base,
            llm_enabled: false,
            llm_provider: LlmProvider::Ollama,
            llm_base_url: "http://localhost:11434".to_string(),
            llm_model: "llama3.2".to_string(),
            llm_api_key: String::new(),
        }
    }
}

impl AppPreferences {
    pub fn sanitize(&mut self) {
        self.match_threshold = self.match_threshold.clamp(0.50, 0.80);
        self.new_speaker_threshold = self
            .new_speaker_threshold
            .clamp(0.30, (self.match_threshold - 0.04).clamp(0.30, 0.65));
        self.min_speaker_duration = self.min_speaker_duration.clamp(1.0, 3.5);
        self.overlap_margin = self.overlap_margin.clamp(0.02, 0.20);
        self.vad_threshold = self.vad_threshold.clamp(0.25, 0.85);
        self.whisper_language = normalize_preference_language(&self.whisper_language);
    }

    pub fn restore_calibrated_defaults(&mut self) {
        let defs = Self::default();
        self.match_threshold = defs.match_threshold;
        self.new_speaker_threshold = defs.new_speaker_threshold;
        self.min_speaker_duration = defs.min_speaker_duration;
        self.overlap_margin = defs.overlap_margin;
        self.vad_threshold = defs.vad_threshold;
    }

    pub fn language_display_label(code: &str) -> &'static str {
        match normalize_preference_language(code).as_str() {
            "pt-BR" => "Português (pt-BR)",
            "en-US" => "Inglês (en-US)",
            _ => "Auto (detecção >= 3.0s)",
        }
    }

    pub fn default_config_path() -> PathBuf {
        #[cfg(target_os = "macos")]
        {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("vox-scribe")
                    .join("config.json");
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                return PathBuf::from(appdata).join("vox-scribe").join("config.json");
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
                return PathBuf::from(xdg).join("vox-scribe").join("config.json");
            }
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join(".config")
                    .join("vox-scribe")
                    .join("config.json");
            }
        }
        PathBuf::from("vox-scribe-config.json")
    }

    pub fn load_from_path(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(mut prefs) => {
                prefs.sanitize();
                prefs
            }
            Err(_) => Self::default(),
        }
    }

    pub fn save_to_path(&self, path: &Path) -> anyhow::Result<()> {
        let mut clean = self.clone();
        clean.sanitize();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&clean)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

pub fn normalize_preference_language(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    if lower == "pt" || lower == "pt-br" || lower == "pt_br" || lower == "portuguese" {
        "pt-BR".to_string()
    } else if lower == "en" || lower == "en-us" || lower == "en_us" || lower == "english" {
        "en-US".to_string()
    } else {
        "auto".to_string()
    }
}

#[derive(Debug, Clone)]
pub struct SessionState {
    pub session_title: String,
    pub started_at: DateTime<Local>,
    pub participants: Vec<Participant>,
    participant_index: HashMap<u32, usize>,
    pub segments: Vec<TranscriptSegment>,
    pub action_items: Vec<ActionItem>,
    pub status: RecordingStatus,
    pub selected_filter: Option<SpeakerId>,
    pub status_banner: Option<String>,
    pub last_task_extraction_error: Option<String>,
    pub live_input_level: f32,
    next_segment_id: u64,
    next_action_id: u64,
}

impl Default for SessionState {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionState {
    pub fn new() -> Self {
        Self {
            session_title: format!("Reunião {}", Local::now().format("%d/%m/%Y %H:%M")),
            started_at: Local::now(),
            participants: Vec::new(),
            participant_index: HashMap::new(),
            segments: Vec::new(),
            action_items: Vec::new(),
            status: RecordingStatus::Idle,
            selected_filter: None,
            status_banner: None,
            last_task_extraction_error: None,
            live_input_level: 0.0,
            next_segment_id: 1,
            next_action_id: 1,
        }
    }

    pub fn reset_for_new_session(&mut self) {
        self.session_title = format!("Reunião {}", Local::now().format("%d/%m/%Y %H:%M"));
        self.started_at = Local::now();
        self.participants.clear();
        self.participant_index.clear();
        self.segments.clear();
        self.action_items.clear();
        self.selected_filter = None;
        self.status_banner = None;
        self.last_task_extraction_error = None;
        self.live_input_level = 0.0;
        self.next_segment_id = 1;
        self.next_action_id = 1;
    }

    /// Ensures a participant with immutable ID `id` exists and returns it.
    pub fn ensure_participant(&mut self, id: u32) -> &Participant {
        if !self.participant_index.contains_key(&id) {
            let idx = self.participants.len();
            self.participants.push(Participant::new(id));
            self.participant_index.insert(id, idx);
        }
        let idx = self.participant_index[&id];
        &self.participants[idx]
    }

    /// Creates a new manual participant (used when reassigning an unrecognized segment
    /// to a brand-new speaker in the UI).
    pub fn create_manual_participant(&mut self, custom_name: Option<String>) -> u32 {
        let next_id = self
            .participants
            .iter()
            .map(|p| p.id)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let mut p = Participant::new(next_id);
        if let Some(name) = custom_name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                p.display_name = trimmed.to_string();
            }
        }
        let idx = self.participants.len();
        self.participants.push(p);
        self.participant_index.insert(next_id, idx);
        next_id
    }

    /// Renames a participant by immutable ID. All transcript segments and action items
    /// referencing `SpeakerId::Known(id)` immediately resolve to the new `display_name`.
    pub fn rename_participant(&mut self, id: u32, new_name: String) {
        if let Some(&idx) = self.participant_index.get(&id) {
            let trimmed = new_name.trim();
            if trimmed.is_empty() {
                self.participants[idx].display_name =
                    self.participants[idx].default_label.clone();
            } else {
                self.participants[idx].display_name = trimmed.to_string();
            }
        }
    }

    #[allow(dead_code)]
    pub fn push_segment(
        &mut self,
        start_secs: f64,
        end_secs: f64,
        speaker_id: SpeakerId,
        confidence: f32,
        unrecognized_reason: Option<UnrecognizedReason>,
        text: String,
    ) -> u64 {
        self.push_segment_with_embedding(
            start_secs,
            end_secs,
            speaker_id,
            confidence,
            unrecognized_reason,
            text,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_segment_with_embedding(
        &mut self,
        start_secs: f64,
        end_secs: f64,
        speaker_id: SpeakerId,
        confidence: f32,
        unrecognized_reason: Option<UnrecognizedReason>,
        text: String,
        embedding: Option<Vec<f32>>,
    ) -> u64 {
        if let SpeakerId::Known(id) = speaker_id {
            self.ensure_participant(id);
        }
        let id = self.next_segment_id;
        self.next_segment_id += 1;
        let mut merged_id = id;
        self.segments.push(TranscriptSegment {
            id,
            start_secs,
            end_secs,
            speaker_id,
            confidence,
            unrecognized_reason,
            text,
            manually_reassigned: false,
            auto_resolved_after_calibration: false,
            embedding,
        });
        if matches!(speaker_id, SpeakerId::Known(_)) {
            self.merge_adjacent_same_speaker_turns(TURN_MERGE_MAX_GAP_SECS);
            if let Some(last) = self.segments.last() {
                merged_id = last.id;
            }
        }
        merged_id
    }

    /// Post-processing Turn Merging pass: concatenates consecutive segments belonging
    /// to the same known speaker whenever the silence gap between them is `< max_gap_secs`
    /// (`1.5s`), merging timestamps, text, and weighted L2-normalized voice embeddings.
    pub fn merge_adjacent_same_speaker_turns(&mut self, max_gap_secs: f64) -> usize {
        if self.segments.len() < 2 {
            return 0;
        }
        let mut merged_count = 0usize;
        let mut out: Vec<TranscriptSegment> = Vec::with_capacity(self.segments.len());

        for curr in self.segments.drain(..) {
            if let Some(prev) = out.last_mut() {
                let same_known = matches!(prev.speaker_id, SpeakerId::Known(_))
                    && prev.speaker_id == curr.speaker_id;
                let gap = curr.start_secs - prev.end_secs;
                if same_known && gap < max_gap_secs {
                    let prev_dur = prev.duration_secs().max(0.2) as f32;
                    let curr_dur = curr.duration_secs().max(0.2) as f32;
                    prev.end_secs = prev.end_secs.max(curr.end_secs);

                    let curr_trimmed = curr.text.trim();
                    if !curr_trimmed.is_empty() {
                        if !prev.text.trim().is_empty() {
                            prev.text.push(' ');
                        }
                        prev.text.push_str(curr_trimmed);
                    }

                    prev.confidence = prev.confidence.max(curr.confidence);
                    prev.manually_reassigned |= curr.manually_reassigned;
                    prev.auto_resolved_after_calibration |= curr.auto_resolved_after_calibration;
                    prev.embedding = merge_weighted_embeddings(
                        prev.embedding.take(),
                        prev_dur,
                        curr.embedding,
                        curr_dur,
                    );
                    merged_count += 1;
                    continue;
                }
            }
            out.push(curr);
        }

        self.segments = out;
        merged_count
    }

    /// Merges `source_id` into `target_id` inside session state:
    /// transfers all speech blocks & action items, updates filters, removes `source_id`
    /// from the active participants list, and merges consecutive same-speaker turns.
    pub fn merge_participants(&mut self, source_id: u32, target_id: u32) -> usize {
        if source_id == target_id {
            return 0;
        }
        self.ensure_participant(target_id);

        let src = SpeakerId::Known(source_id);
        let dst = SpeakerId::Known(target_id);
        let mut moved_segments = 0usize;

        for seg in &mut self.segments {
            if seg.speaker_id == src {
                seg.speaker_id = dst;
                seg.unrecognized_reason = None;
                moved_segments += 1;
            }
        }
        for item in &mut self.action_items {
            if item.speaker_id == src {
                item.speaker_id = dst;
            }
        }
        if self.selected_filter == Some(src) {
            self.selected_filter = Some(dst);
        }

        self.participants.retain(|p| p.id != source_id);
        self.participant_index.clear();
        for (idx, p) in self.participants.iter().enumerate() {
            self.participant_index.insert(p.id, idx);
        }

        self.merge_adjacent_same_speaker_turns(TURN_MERGE_MAX_GAP_SECS);
        moved_segments
    }

    pub fn reassign_segment(&mut self, segment_id: u64, new_speaker: SpeakerId) {
        if let SpeakerId::Known(id) = new_speaker {
            self.ensure_participant(id);
        }
        if let Some(seg) = self.segments.iter_mut().find(|s| s.id == segment_id) {
            seg.speaker_id = new_speaker;
            seg.manually_reassigned = true;
            seg.auto_resolved_after_calibration = false;
            if new_speaker.is_unrecognized() {
                seg.unrecognized_reason = Some(UnrecognizedReason::Manual);
            } else {
                seg.unrecognized_reason = None;
                seg.confidence = 1.0;
            }
        }
    }

    pub fn set_action_items(&mut self, items: Vec<NewActionItem>) {
        self.action_items.clear();
        for item in items {
            if let SpeakerId::Known(id) = item.speaker_id {
                self.ensure_participant(id);
            }
            let id = self.next_action_id;
            self.next_action_id += 1;
            self.action_items.push(ActionItem {
                id,
                speaker_id: item.speaker_id,
                task: item.task,
                deadline: item.deadline,
                source_timestamp_secs: item.source_timestamp_secs,
                source_quote: item.source_quote,
                completed: false,
            });
        }
    }

    pub fn resolve_speaker_name(&self, speaker_id: SpeakerId) -> String {
        match speaker_id {
            SpeakerId::Unrecognized => UNRECOGNIZED_LABEL.to_string(),
            SpeakerId::Known(id) => self
                .participant_index
                .get(&id)
                .and_then(|&idx| self.participants.get(idx))
                .map(|p| p.display_name.clone())
                .unwrap_or_else(|| sequential_participant_label(id)),
        }
    }

    pub fn resolve_speaker_color(&self, speaker_id: SpeakerId) -> [u8; 3] {
        match speaker_id {
            SpeakerId::Unrecognized => [239, 83, 80],
            SpeakerId::Known(id) => self
                .participant_index
                .get(&id)
                .and_then(|&idx| self.participants.get(idx))
                .map(|p| p.color)
                .unwrap_or_else(|| PARTICIPANT_PALETTE[(id as usize) % PARTICIPANT_PALETTE.len()]),
        }
    }

    pub fn participant_stats(&self, speaker_id: SpeakerId) -> (usize, f64) {
        let mut count = 0usize;
        let mut secs = 0.0f64;
        for seg in &self.segments {
            if seg.speaker_id == speaker_id {
                count += 1;
                secs += seg.duration_secs();
            }
        }
        (count, secs)
    }

    pub fn find_speaker_by_id_or_name(&self, id_hint: Option<&str>, name: &str) -> SpeakerId {
        if let Some(raw_id) = id_hint {
            let trimmed = raw_id.trim();
            if trimmed.eq_ignore_ascii_case("unrecognized")
                || trimmed.eq_ignore_ascii_case("não reconhecido")
                || trimmed.eq_ignore_ascii_case("nao reconhecido")
            {
                return SpeakerId::Unrecognized;
            }
            if let Ok(num) = trimmed.parse::<u32>() {
                if self.participant_index.contains_key(&num) {
                    return SpeakerId::Known(num);
                }
            }
        }
        self.find_speaker_by_name(name)
    }

    pub fn find_speaker_by_name(&self, name: &str) -> SpeakerId {
        let needle = name.trim().to_lowercase();
        if needle.is_empty()
            || needle == UNRECOGNIZED_LABEL.to_lowercase()
            || needle == "nao reconhecido"
            || needle == "unrecognized"
        {
            return SpeakerId::Unrecognized;
        }
        for p in &self.participants {
            if p.display_name.to_lowercase() == needle
                || p.default_label.to_lowercase() == needle
            {
                return SpeakerId::Known(p.id);
            }
        }
        // Prefix/first-name fallback when unique
        let matches: Vec<u32> = self
            .participants
            .iter()
            .filter(|p| {
                let disp = p.display_name.to_lowercase();
                disp.split_whitespace().next() == Some(needle.as_str())
                    || disp.contains(&needle)
            })
            .map(|p| p.id)
            .collect();
        if matches.len() == 1 {
            return SpeakerId::Known(matches[0]);
        }
        SpeakerId::Unrecognized
    }

    /// Merges consecutive segments from the same speaker into coherent conversational turns
    /// with updated participant display names.
    pub fn consolidate_turns(&self) -> Vec<ConsolidatedTurn> {
        let mut turns: Vec<ConsolidatedTurn> = Vec::new();
        for seg in &self.segments {
            let trimmed = seg.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(last) = turns.last_mut() {
                if last.speaker_id == seg.speaker_id {
                    last.end_secs = seg.end_secs.max(last.end_secs);
                    if !last.text.is_empty() {
                        last.text.push(' ');
                    }
                    last.text.push_str(trimmed);
                    continue;
                }
            }
            turns.push(ConsolidatedTurn {
                speaker_id: seg.speaker_id,
                speaker_name: self.resolve_speaker_name(seg.speaker_id),
                start_secs: seg.start_secs,
                end_secs: seg.end_secs,
                text: trimmed.to_string(),
            });
        }
        turns
    }

    pub fn format_consolidated_transcript(&self) -> String {
        let mut out = String::new();
        for turn in self.consolidate_turns() {
            let ts = format_mm_ss(turn.start_secs);
            out.push_str(&format!("[{ts}] {}: {}\n", turn.speaker_name, turn.text));
        }
        out
    }

    pub fn export_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!("# {}\n\n", self.session_title));
        md.push_str(&format!(
            "- **Data:** {}\n",
            self.started_at.format("%d/%m/%Y %H:%M:%S")
        ));
        md.push_str(&format!(
            "- **Participantes detectados:** {}\n",
            self.participants.len()
        ));
        md.push_str(&format!("- **Segmentos:** {}\n\n", self.segments.len()));

        md.push_str("## Participantes\n\n");
        for p in &self.participants {
            let (count, secs) = self.participant_stats(SpeakerId::Known(p.id));
            md.push_str(&format!(
                "- **{}** ({} falas, {})\n",
                p.display_name,
                count,
                format_mm_ss(secs)
            ));
        }
        let (unrec_count, unrec_secs) = self.participant_stats(SpeakerId::Unrecognized);
        if unrec_count > 0 {
            md.push_str(&format!(
                "- **{}** ({} falas, {})\n",
                UNRECOGNIZED_LABEL,
                unrec_count,
                format_mm_ss(unrec_secs)
            ));
        }

        md.push_str("\n## Transcrição Completa\n\n");
        for seg in &self.segments {
            let speaker = self.resolve_speaker_name(seg.speaker_id);
            let ts = seg.formatted_timestamp();
            if let Some(reason) = seg.unrecognized_reason {
                md.push_str(&format!(
                    "- **[{}]** **{}** *({})*: {}\n",
                    ts,
                    speaker,
                    reason.short_label(),
                    seg.text.trim()
                ));
            } else {
                md.push_str(&format!("- **[{}]** **{}**: {}\n", ts, speaker, seg.text.trim()));
            }
        }

        md.push_str("\n## Tarefas a Seguir por Participante\n\n");
        if self.action_items.is_empty() {
            md.push_str("_Nenhuma tarefa identificada._\n");
        } else {
            let mut grouped: Vec<(SpeakerId, Vec<&ActionItem>)> = Vec::new();
            for p in &self.participants {
                let sid = SpeakerId::Known(p.id);
                let items: Vec<&ActionItem> =
                    self.action_items.iter().filter(|a| a.speaker_id == sid).collect();
                if !items.is_empty() {
                    grouped.push((sid, items));
                }
            }
            let unrec_items: Vec<&ActionItem> = self
                .action_items
                .iter()
                .filter(|a| a.speaker_id == SpeakerId::Unrecognized)
                .collect();
            if !unrec_items.is_empty() {
                grouped.push((SpeakerId::Unrecognized, unrec_items));
            }

            for (sid, items) in grouped {
                md.push_str(&format!("### {}\n\n", self.resolve_speaker_name(sid)));
                for item in items {
                    let check = if item.completed { "x" } else { " " };
                    let deadline_str = item
                        .deadline
                        .as_deref()
                        .map(|d| format!(" _(Prazo: {d})_"))
                        .unwrap_or_default();
                    let ts_str = item
                        .source_timestamp_secs
                        .map(|t| format!(" `[{}]`", format_mm_ss(t)))
                        .unwrap_or_default();
                    let quote_str = item
                        .source_quote
                        .as_deref()
                        .map(|q| format!(" — _\"{}\"_", q.trim()))
                        .unwrap_or_default();
                    md.push_str(&format!(
                        "- [{check}] {}{}{}{}\n",
                        item.task, deadline_str, ts_str, quote_str
                    ));
                }
                md.push('\n');
            }
        }

        md
    }

    pub fn export_json(&self) -> serde_json::Result<String> {
        #[derive(Serialize)]
        struct ExportParticipant<'a> {
            id: u32,
            default_label: &'a str,
            display_name: &'a str,
            segment_count: usize,
            speaking_duration_secs: f64,
        }

        #[derive(Serialize)]
        struct ExportSegment<'a> {
            id: u64,
            start_secs: f64,
            end_secs: f64,
            timestamp: String,
            speaker_id: SpeakerId,
            speaker_name: String,
            confidence: f32,
            unrecognized_reason: Option<UnrecognizedReason>,
            manually_reassigned: bool,
            auto_resolved_after_calibration: bool,
            text: &'a str,
        }

        #[derive(Serialize)]
        struct ExportActionItem<'a> {
            id: u64,
            speaker_id: SpeakerId,
            participant_name: String,
            task: &'a str,
            deadline: Option<&'a str>,
            source_timestamp_secs: Option<f64>,
            source_quote: Option<&'a str>,
            completed: bool,
        }

        #[derive(Serialize)]
        struct ExportPayload<'a> {
            session_title: &'a str,
            started_at: String,
            participants: Vec<ExportParticipant<'a>>,
            segments: Vec<ExportSegment<'a>>,
            action_items: Vec<ExportActionItem<'a>>,
        }

        let participants = self
            .participants
            .iter()
            .map(|p| {
                let (count, secs) = self.participant_stats(SpeakerId::Known(p.id));
                ExportParticipant {
                    id: p.id,
                    default_label: &p.default_label,
                    display_name: &p.display_name,
                    segment_count: count,
                    speaking_duration_secs: secs,
                }
            })
            .collect();

        let segments = self
            .segments
            .iter()
            .map(|s| ExportSegment {
                id: s.id,
                start_secs: s.start_secs,
                end_secs: s.end_secs,
                timestamp: s.formatted_timestamp(),
                speaker_id: s.speaker_id,
                speaker_name: self.resolve_speaker_name(s.speaker_id),
                confidence: s.confidence,
                unrecognized_reason: s.unrecognized_reason,
                manually_reassigned: s.manually_reassigned,
                auto_resolved_after_calibration: s.auto_resolved_after_calibration,
                text: &s.text,
            })
            .collect();

        let action_items = self
            .action_items
            .iter()
            .map(|a| ExportActionItem {
                id: a.id,
                speaker_id: a.speaker_id,
                participant_name: self.resolve_speaker_name(a.speaker_id),
                task: &a.task,
                deadline: a.deadline.as_deref(),
                source_timestamp_secs: a.source_timestamp_secs,
                source_quote: a.source_quote.as_deref(),
                completed: a.completed,
            })
            .collect();

        let payload = ExportPayload {
            session_title: &self.session_title,
            started_at: self.started_at.to_rfc3339(),
            participants,
            segments,
            action_items,
        };

        serde_json::to_string_pretty(&payload)
    }
}

pub fn format_mm_ss(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    let mins = total / 60;
    let rem_secs = total % 60;
    format!("{mins:02}:{rem_secs:02}")
}

fn merge_weighted_embeddings(
    a: Option<Vec<f32>>,
    w_a: f32,
    b: Option<Vec<f32>>,
    w_b: f32,
) -> Option<Vec<f32>> {
    match (a, b) {
        (Some(va), Some(vb)) if va.len() == vb.len() && !va.is_empty() => {
            let mut merged: Vec<f32> = va
                .iter()
                .zip(vb.iter())
                .map(|(&x, &y)| x * w_a + y * w_b)
                .collect();
            let norm: f32 = merged.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > 1e-12 {
                for v in &mut merged {
                    *v /= norm;
                }
            }
            Some(merged)
        }
        (Some(va), _) => Some(va),
        (None, Some(vb)) => Some(vb),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequential_labels_work() {
        assert_eq!(sequential_participant_label(0), "Participante A");
        assert_eq!(sequential_participant_label(1), "Participante B");
        assert_eq!(sequential_participant_label(25), "Participante Z");
        assert_eq!(sequential_participant_label(26), "Participante AA");
    }

    #[test]
    fn renaming_updates_segments_and_tasks_immediately() {
        let mut state = SessionState::new();
        let seg_id = state.push_segment(
            5.0,
            10.0,
            SpeakerId::Known(0),
            0.88,
            None,
            "Vou enviar o relatório hoje.".to_string(),
        );
        state.set_action_items(vec![NewActionItem {
            speaker_id: SpeakerId::Known(0),
            task: "Enviar o relatório".to_string(),
            deadline: Some("hoje".to_string()),
            source_timestamp_secs: Some(5.0),
            source_quote: Some("Vou enviar o relatório hoje.".to_string()),
        }]);

        assert_eq!(state.resolve_speaker_name(SpeakerId::Known(0)), "Participante A");
        state.rename_participant(0, "Carlos".to_string());
        assert_eq!(state.resolve_speaker_name(SpeakerId::Known(0)), "Carlos");

        let md = state.export_markdown();
        assert!(md.contains("**Carlos**: Vou enviar o relatório hoje."));
        assert!(md.contains("### Carlos"));
        assert!(!md.contains("Participante A"));

        state.reassign_segment(seg_id, SpeakerId::Unrecognized);
        assert_eq!(
            state.segments[0].unrecognized_reason,
            Some(UnrecognizedReason::Manual)
        );
    }

    #[test]
    fn merges_adjacent_same_speaker_turns_under_gap_threshold_and_participants() {
        let mut state = SessionState::new();
        // Two turns by Known(0) separated by 0.9s (< 1.5s) -> auto merged into 1 block
        state.push_segment(
            0.0,
            4.0,
            SpeakerId::Known(0),
            0.90,
            None,
            "Bom dia pessoal,".to_string(),
        );
        state.push_segment(
            4.9,
            8.5,
            SpeakerId::Known(0),
            0.85,
            None,
            "vamos começar a revisão.".to_string(),
        );
        assert_eq!(state.segments.len(), 1);
        assert_eq!(state.segments[0].end_secs, 8.5);
        assert_eq!(
            state.segments[0].text,
            "Bom dia pessoal, vamos começar a revisão."
        );

        // Turn by Known(1) separated by 0.4s -> stays separate until merged manually
        state.push_segment(
            8.9,
            12.0,
            SpeakerId::Known(1),
            0.70,
            None,
            "Com certeza.".to_string(),
        );
        assert_eq!(state.segments.len(), 2);

        // Turn by Known(0) separated by 2.0s (>= 1.5s) from previous -> stays separate
        state.push_segment(
            14.0,
            17.0,
            SpeakerId::Known(0),
            0.92,
            None,
            "Primeiro item da pauta.".to_string(),
        );
        assert_eq!(state.segments.len(), 3);

        // Merge Participant 1 into Participant 0 -> segments transfer & consecutive blocks (< 1.5s) merge!
        state.merge_participants(1, 0);
        assert_eq!(state.participants.len(), 1);
        assert_eq!(state.segments.len(), 2);
        assert_eq!(state.segments[0].speaker_id, SpeakerId::Known(0));
        assert_eq!(state.segments[0].end_secs, 12.0);
        assert!(state.segments[0].text.contains("Com certeza."));
    }

    #[test]
    fn preferences_persist_and_restore_calibrated_defaults() {
        let mut prefs = AppPreferences::default();
        assert!((prefs.match_threshold - 0.62).abs() < 1e-6);
        assert!((prefs.new_speaker_threshold - 0.50).abs() < 1e-6);
        assert!((prefs.min_speaker_duration - 1.8).abs() < 1e-6);

        prefs.match_threshold = 0.72;
        prefs.new_speaker_threshold = 0.54;
        prefs.min_speaker_duration = 2.4;
        prefs.whisper_language = "pt".to_string();

        let tmp = std::env::temp_dir().join("vox_scribe_prefs_test.json");
        prefs.save_to_path(&tmp).expect("should write config.json");
        let loaded = AppPreferences::load_from_path(&tmp);
        let _ = std::fs::remove_file(&tmp);

        assert!((loaded.match_threshold - 0.72).abs() < 1e-5);
        assert!((loaded.new_speaker_threshold - 0.54).abs() < 1e-5);
        assert!((loaded.min_speaker_duration - 2.4).abs() < 1e-5);
        assert_eq!(loaded.whisper_language, "pt-BR");

        let mut restored = loaded;
        restored.restore_calibrated_defaults();
        assert!((restored.match_threshold - 0.62).abs() < 1e-6);
        assert!((restored.new_speaker_threshold - 0.50).abs() < 1e-6);
        assert!((restored.min_speaker_duration - 1.8).abs() < 1e-6);
    }
}
