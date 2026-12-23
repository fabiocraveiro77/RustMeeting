use anyhow::{Context, Result};
use ndarray::Array3;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

use parking_lot::RwLock;

use crate::audio::TARGET_SAMPLE_RATE;
use crate::ml::vad::{SCD_HOP_SAMPLES, SCD_WINDOW_SAMPLES};
use crate::state::{SpeakerId, TranscriptSegment, UnrecognizedReason};

pub const MANUAL_EMBEDDING_WEIGHT: f32 = 3.0;
pub const SCD_CONTINUITY_THRESHOLD: f32 = 0.62;
pub const SCD_REQUIRED_CONSECUTIVE_STEPS: usize = 2; // 2 * 0.4s = 0.8s hysteresis
pub const GALLERY_MAX_SIZE: usize = 10;
pub const GALLERY_TOP_K: usize = 3;
const EMA_ALPHA: f32 = 0.20;
const GREY_ZONE_ACTIVE_WINDOW_SECS: f64 = 1.2;
const MICRO_SEGMENT_PREV_GAP_SECS: f64 = 1.0;

const MEL_BINS: usize = 80;
const FFT_SIZE: usize = 512;
const FRAME_LEN: usize = 400; // 25 ms @ 16 kHz
const FRAME_HOP: usize = 160; // 10 ms @ 16 kHz
const PRE_EMPHASIS: f32 = 0.97;

/// Computes cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Extracts Kaldi-compatible 80-dimensional log-Mel filterbank features
/// with Povey windowing and per-utterance Cepstral Mean Normalization (CMN)
/// for WeSpeaker / ECAPA-TDNN ONNX models.
pub struct KaldiFbankExtractor {
    window: Vec<f32>,
    mel_filters: Vec<Vec<(usize, f32)>>,
}

impl Default for KaldiFbankExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl KaldiFbankExtractor {
    pub fn new() -> Self {
        // Povey window: Hann^0.85
        let window: Vec<f32> = (0..FRAME_LEN)
            .map(|i| {
                let hann = 0.5 - 0.5 * ((2.0 * PI * i as f32) / (FRAME_LEN - 1) as f32).cos();
                hann.powf(0.85)
            })
            .collect();

        let mel_filters = build_mel_filterbank(
            TARGET_SAMPLE_RATE as f32,
            FFT_SIZE,
            MEL_BINS,
            20.0,
            7600.0,
        );

        Self {
            window,
            mel_filters,
        }
    }

    /// Returns a `[num_frames, 80]` tensor ready for `[1, num_frames, 80]` ONNX input.
    pub fn extract(&self, samples_16k: &[f32]) -> Array3<f32> {
        if samples_16k.len() < FRAME_LEN {
            return Array3::zeros((1, 1, MEL_BINS));
        }

        let num_frames = (samples_16k.len() - FRAME_LEN) / FRAME_HOP + 1;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let mut features = Array3::<f32>::zeros((1, num_frames, MEL_BINS));
        let mut fft_buf = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];
        let num_bins = FFT_SIZE / 2 + 1;
        let mut power_spec = vec![0.0f32; num_bins];

        for frame_idx in 0..num_frames {
            let start = frame_idx * FRAME_HOP;
            let frame = &samples_16k[start..start + FRAME_LEN];

            // Remove DC offset and apply pre-emphasis + Povey window
            let mean: f32 = frame.iter().copied().sum::<f32>() / FRAME_LEN as f32;
            for i in 0..FFT_SIZE {
                if i < FRAME_LEN {
                    let cur = frame[i] - mean;
                    let prev = if i > 0 { frame[i - 1] - mean } else { cur };
                    let pre = cur - PRE_EMPHASIS * prev;
                    fft_buf[i] = Complex::new(pre * self.window[i], 0.0);
                } else {
                    fft_buf[i] = Complex::new(0.0, 0.0);
                }
            }

            fft.process(&mut fft_buf);

            for (k, p) in power_spec.iter_mut().enumerate() {
                *p = fft_buf[k].norm_sqr();
            }

            for (m, weights) in self.mel_filters.iter().enumerate() {
                let mut energy = 0.0f32;
                for &(bin, w) in weights {
                    energy += power_spec[bin] * w;
                }
                features[[0, frame_idx, m]] = energy.max(1e-10).ln();
            }
        }

        // Cepstral Mean Normalization (CMN) along time axis
        for m in 0..MEL_BINS {
            let mut sum = 0.0f32;
            for t in 0..num_frames {
                sum += features[[0, t, m]];
            }
            let mean = sum / num_frames as f32;
            for t in 0..num_frames {
                features[[0, t, m]] -= mean;
            }
        }

        features
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_mel_filterbank(
    sample_rate: f32,
    fft_size: usize,
    num_bins: usize,
    low_freq: f32,
    high_freq: f32,
) -> Vec<Vec<(usize, f32)>> {
    let low_mel = hz_to_mel(low_freq);
    let high_mel = hz_to_mel(high_freq);
    let mut mel_points = Vec::with_capacity(num_bins + 2);
    for i in 0..=(num_bins + 1) {
        let m = low_mel + (high_mel - low_mel) * (i as f32 / (num_bins + 1) as f32);
        mel_points.push(mel_to_hz(m));
    }

    let num_fft_bins = fft_size / 2 + 1;
    let bin_freq = sample_rate / fft_size as f32;

    let mut filters = Vec::with_capacity(num_bins);
    for m in 1..=num_bins {
        let left = mel_points[m - 1];
        let center = mel_points[m];
        let right = mel_points[m + 1];

        let mut weights = Vec::new();
        for k in 0..num_fft_bins {
            let freq = k as f32 * bin_freq;
            let w = if freq >= left && freq <= center && center > left {
                (freq - left) / (center - left)
            } else if freq > center && freq <= right && right > center {
                (right - freq) / (right - center)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((k, w));
            }
        }
        filters.push(weights);
    }

    filters
}

/// ONNX Runtime speaker embedding extractor (WeSpeaker ResNet34-LM / ECAPA-TDNN compatible).
pub struct SpeakerEmbedder {
    session: Session,
    input_name: String,
    output_name: String,
    fbank: KaldiFbankExtractor,
}

impl SpeakerEmbedder {
    pub fn load(env: &Environment, model_path: &Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Falha ao criar SessionBuilder (SpeakerEmbedder): {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Falha ao configurar otimização (SpeakerEmbedder): {e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("Falha ao configurar threads (SpeakerEmbedder): {e}"))?
            .commit_from_file(model_path)
            .with_context(|| {
                format!(
                    "Falha ao carregar modelo de speaker embedding em {}",
                    model_path.display()
                )
            })?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "feats".to_string());
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "embs".to_string());

        Ok(Self {
            session,
            input_name,
            output_name,
            fbank: KaldiFbankExtractor::new(),
        })
    }

    pub fn io_summary(&self) -> String {
        let ins: Vec<String> = self
            .session
            .inputs()
            .iter()
            .map(|i| format!("{}:{:?}", i.name(), i.dtype()))
            .collect();
        let outs: Vec<String> = self
            .session
            .outputs()
            .iter()
            .map(|o| format!("{}:{:?}", o.name(), o.dtype()))
            .collect();
        format!(
            "selected_in={} all_in=[{}] | selected_out={} all_out=[{}]",
            self.input_name,
            ins.join(", "),
            self.output_name,
            outs.join(", ")
        )
    }

    fn remove_dc(samples_16k: &[f32]) -> Vec<f32> {
        if samples_16k.is_empty() {
            return Vec::new();
        }
        let dc_mean =
            (samples_16k.iter().map(|&s| s as f64).sum::<f64>() / samples_16k.len() as f64) as f32;
        samples_16k.iter().map(|&s| s - dc_mean).collect()
    }

    fn detect_active_frames(dc_free: &[f32]) -> Vec<bool> {
        const WIN: usize = 320; // 20 ms @ 16 kHz
        let frame_rms: Vec<f32> = dc_free
            .chunks(WIN)
            .map(crate::audio::capture::compute_rms)
            .collect();
        if frame_rms.len() < 4 {
            return vec![true; frame_rms.len()];
        }

        let mut sorted = frame_rms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p90 = sorted[(sorted.len() * 9 / 10).min(sorted.len() - 1)];
        let gate = (p90 * 0.06).max(0.004);

        let mut keep: Vec<bool> = frame_rms.iter().map(|&r| r >= gate).collect();
        // Bridge short silent consonant dips (<= 5 frames = 100ms) inside active speech
        let mut i = 0;
        while i < keep.len() {
            if !keep[i] {
                let gap_start = i;
                while i < keep.len() && !keep[i] {
                    i += 1;
                }
                let has_left = gap_start > 0;
                let has_right = i < keep.len();
                if has_left && has_right && (i - gap_start) <= 5 {
                    for k in &mut keep[gap_start..i] {
                        *k = true;
                    }
                }
            } else {
                i += 1;
            }
        }

        // Add 2-frame (40ms) boundary collar so syllable onsets/offsets are never truncated
        let mut padded = keep.clone();
        for (idx, &k) in keep.iter().enumerate() {
            if k {
                for off in idx.saturating_sub(2)..=(idx + 2).min(keep.len() - 1) {
                    padded[off] = true;
                }
            }
        }
        padded
    }

    /// Returns the number of samples containing active conditioned speech (before any fallback).
    pub fn conditioned_active_len(samples_16k: &[f32]) -> usize {
        if samples_16k.len() < FRAME_LEN {
            return 0;
        }
        let dc_free = Self::remove_dc(samples_16k);
        let padded = Self::detect_active_frames(&dc_free);
        const WIN: usize = 320;
        padded
            .iter()
            .enumerate()
            .filter(|(_, &k)| k)
            .map(|(idx, _)| (((idx + 1) * WIN).min(dc_free.len())).saturating_sub(idx * WIN))
            .sum()
    }

    /// Trims leading/trailing & long (`> 120ms`) silence pauses while keeping short consonant dips
    /// intact, removes DC offset, normalizes RMS to `-20 dBFS`, and scales to Kaldi 16-bit PCM range.
    pub fn condition_speech_for_embedding(samples_16k: &[f32]) -> Vec<f32> {
        if samples_16k.len() < FRAME_LEN {
            return samples_16k.to_vec();
        }
        let dc_free = Self::remove_dc(samples_16k);
        let padded = Self::detect_active_frames(&dc_free);

        const WIN: usize = 320;
        let mut trimmed = Vec::with_capacity(dc_free.len());
        for (idx, &k) in padded.iter().enumerate() {
            if k {
                let s = idx * WIN;
                let e = ((idx + 1) * WIN).min(dc_free.len());
                trimmed.extend_from_slice(&dc_free[s..e]);
            }
        }
        let voiced = if trimmed.len() >= FRAME_LEN * 8 {
            trimmed
        } else {
            dc_free
        };

        let rms = crate::audio::capture::compute_rms(&voiced).max(1e-5);
        let gain = (0.10 / rms).clamp(0.25, 16.0);
        voiced
            .into_iter()
            .map(|s| (s * gain).clamp(-0.98, 0.98) * 32_768.0)
            .collect()
    }

    pub fn extract_embedding(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let conditioned = Self::condition_speech_for_embedding(samples_16k);
        let feats = self.fbank.extract(&conditioned);
        let input_val = ort::value::TensorRef::from_array_view(feats.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_val])?;

        let emb_arr = outputs[self.output_name.as_str()].try_extract_array::<f32>()?;
        let mut emb: Vec<f32> = emb_arr.iter().copied().collect();
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

#[derive(Debug, Clone)]
struct SpeakerCentroid {
    id: u32,
    centroid: Vec<f32>,
    ema_centroid: Vec<f32>,
    /// Gallery of up to `GALLERY_MAX_SIZE` pure representative auto embeddings.
    auto_embeddings: Vec<(Option<u64>, Vec<f32>)>,
    /// Manually calibrated embeddings (`3.0x` priority).
    manual_embeddings: Vec<(Option<u64>, Vec<f32>)>,
    utterance_count: usize,
}

impl SpeakerCentroid {
    /// Scores `query_emb` against this speaker's gallery (manual 3.0x + up to 10 pure auto
    /// embeddings) using weighted Top-K (`K = 3`) cosine similarity. Falls back to the
    /// L2 centroid when gallery vectors are empty.
    fn score_similarity(&self, query_emb: &[f32]) -> f32 {
        if query_emb.is_empty() {
            return 0.0;
        }
        let mut weighted_sims: Vec<(f32, f32)> = Vec::with_capacity(
            self.manual_embeddings.len() + self.auto_embeddings.len(),
        );
        for (_, emb) in &self.manual_embeddings {
            weighted_sims.push((cosine_similarity(query_emb, emb), MANUAL_EMBEDDING_WEIGHT));
        }
        for (_, emb) in &self.auto_embeddings {
            weighted_sims.push((cosine_similarity(query_emb, emb), 1.0));
        }
        if weighted_sims.is_empty() {
            return cosine_similarity(query_emb, &self.centroid);
        }

        weighted_sims.sort_by(|a, b| b.0.total_cmp(&a.0));
        let budget = GALLERY_TOP_K as f32;
        let mut used = 0.0f32;
        let mut weighted_sum = 0.0f32;
        for (sim, weight) in weighted_sims {
            let take = weight.min(budget - used);
            if take <= 0.0 {
                break;
            }
            weighted_sum += sim * take;
            used += take;
            if used >= budget - 1e-5 {
                break;
            }
        }
        if used > 0.0 {
            weighted_sum / used
        } else {
            cosine_similarity(query_emb, &self.centroid)
        }
    }

    fn insert_pure_auto(&mut self, norm_emb: &[f32], seg_id: Option<u64>) {
        if let Some(sid) = seg_id {
            if self.auto_embeddings.iter().any(|(id, _)| *id == Some(sid))
                || self.manual_embeddings.iter().any(|(id, _)| *id == Some(sid))
            {
                return;
            }
        }
        if norm_emb.is_empty() {
            return;
        }

        let max_auto = GALLERY_MAX_SIZE.saturating_sub(self.manual_embeddings.len().min(4)).max(4);
        if self.auto_embeddings.len() >= max_auto {
            // Evict the auto embedding most redundant with the rest (or weakest core alignment)
            // so the 10-slot gallery stays both pure and prosodically diverse.
            if let Some((drop_idx, _)) = self
                .auto_embeddings
                .iter()
                .enumerate()
                .map(|(idx, (_, emb))| {
                    let core = cosine_similarity(emb, &self.centroid);
                    (idx, core)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                if drop_idx > 0 {
                    self.auto_embeddings.remove(drop_idx);
                } else {
                    self.auto_embeddings.remove(0);
                }
            }
        }
        self.auto_embeddings.push((seg_id, norm_emb.to_vec()));
    }

    fn update_ema(&mut self, norm_emb: &[f32], seg_id: Option<u64>) {
        if norm_emb.is_empty() {
            return;
        }
        if self.ema_centroid.len() == norm_emb.len() {
            for (c, &x) in self.ema_centroid.iter_mut().zip(norm_emb.iter()) {
                *c = (1.0 - EMA_ALPHA) * *c + EMA_ALPHA * x;
            }
            l2_normalize(&mut self.ema_centroid);
        } else {
            self.ema_centroid = norm_emb.to_vec();
        }
        self.insert_pure_auto(norm_emb, seg_id);
        self.blend_effective_centroid();
    }

    fn blend_effective_centroid(&mut self) -> bool {
        let dim = self
            .manual_embeddings
            .first()
            .map(|(_, v)| v.len())
            .or_else(|| {
                if self.ema_centroid.is_empty() {
                    None
                } else {
                    Some(self.ema_centroid.len())
                }
            })
            .or_else(|| self.auto_embeddings.first().map(|(_, v)| v.len()))
            .unwrap_or(0);
        if dim == 0 {
            return false;
        }

        if self.manual_embeddings.is_empty() && self.ema_centroid.len() == dim {
            self.centroid = self.ema_centroid.clone();
            l2_normalize(&mut self.centroid);
            self.utterance_count = self.auto_embeddings.len();
            return true;
        }

        let mut acc = vec![0.0f32; dim];
        if self.ema_centroid.len() == dim && !self.auto_embeddings.is_empty() {
            let auto_weight = (self.auto_embeddings.len().min(3)) as f32;
            for (a, &x) in acc.iter_mut().zip(self.ema_centroid.iter()) {
                *a += auto_weight * x;
            }
        }
        for (_, emb) in &self.manual_embeddings {
            for (a, &x) in acc.iter_mut().zip(emb.iter()) {
                *a += MANUAL_EMBEDDING_WEIGHT * x;
            }
        }
        l2_normalize(&mut acc);
        self.centroid = acc;
        self.utterance_count = self.auto_embeddings.len() + self.manual_embeddings.len();
        true
    }

    fn recompute_centroid(&mut self) -> bool {
        let dim = self
            .manual_embeddings
            .first()
            .map(|(_, v)| v.len())
            .or_else(|| self.auto_embeddings.first().map(|(_, v)| v.len()))
            .unwrap_or(0);
        if dim == 0 {
            return false;
        }

        if !self.auto_embeddings.is_empty() {
            let mut ema = vec![0.0f32; dim];
            for (_, emb) in &self.auto_embeddings {
                for (a, &x) in ema.iter_mut().zip(emb.iter()) {
                    *a += x;
                }
            }
            l2_normalize(&mut ema);
            self.ema_centroid = ema;
        } else {
            self.ema_centroid.clear();
        }

        self.blend_effective_centroid()
    }
}

#[derive(Debug, Clone)]
pub struct DiarizationResult {
    pub speaker_id: SpeakerId,
    pub confidence: f32,
    pub unrecognized_reason: Option<UnrecognizedReason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiarizationDecisionKind {
    Match,
    GreyZone,
    NewSpeaker,
    Unrecognized,
}

impl DiarizationDecisionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Match => "MATCH",
            Self::GreyZone => "ZONA_CINZENTA",
            Self::NewSpeaker => "NOVO_PARTICIPANTE",
            Self::Unrecognized => "NAO_RECONHECIDO",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiarizationTelemetry {
    pub start_secs: f64,
    pub end_secs: f64,
    pub duration_secs: f32,
    pub clean_speech_secs: f32,
    pub rms_energy: f32,
    pub intra_segment_sim: Option<f32>,
    pub multi_peak_overlap: bool,
    /// `(speaker_id, similarity_score)` for all speakers active BEFORE this decision.
    pub speaker_scores: Vec<(u32, f32)>,
    pub decision: DiarizationDecisionKind,
    pub assigned_speaker: SpeakerId,
    pub confidence: f32,
    pub reason: String,
}

/// Manages speaker identities using 3-band cosine similarity (Match EMA / Grey Zone / New Speaker),
/// temporal continuity hysteresis to prevent ghost participants, and human-in-the-loop weighted calibration.
#[derive(Debug, Clone)]
pub struct SpeakerTracker {
    centroids: Vec<SpeakerCentroid>,
    segment_records: HashMap<u64, (SpeakerId, Vec<f32>)>,
    last_active_speaker: Option<(u32, f64)>,
    next_speaker_id: u32,
    pub similarity_threshold: f32,
    pub new_speaker_threshold: f32,
    pub min_speaker_duration: f32,
    pub overlap_margin: f32,
    pub min_segment_secs: f32,
}

impl SpeakerTracker {
    #[allow(dead_code)]
    pub fn new(match_threshold: f32, overlap_margin: f32) -> Self {
        Self::with_calibration(match_threshold, 0.45, 1.8, overlap_margin)
    }

    pub fn with_calibration(
        match_threshold: f32,
        new_speaker_threshold: f32,
        min_speaker_duration: f32,
        overlap_margin: f32,
    ) -> Self {
        let clamped_match = match_threshold.clamp(0.45, 0.85);
        let clamped_new = new_speaker_threshold.clamp(0.30, (clamped_match - 0.04).clamp(0.30, 0.65));
        Self {
            centroids: Vec::new(),
            segment_records: HashMap::new(),
            last_active_speaker: None,
            next_speaker_id: 0,
            similarity_threshold: clamped_match,
            new_speaker_threshold: clamped_new,
            min_speaker_duration: min_speaker_duration.clamp(1.0, 3.5),
            overlap_margin: overlap_margin.clamp(0.02, 0.25),
            min_segment_secs: 0.40,
        }
    }

    pub fn update_preferences(
        &mut self,
        match_threshold: f32,
        new_speaker_threshold: f32,
        min_speaker_duration: f32,
        overlap_margin: f32,
    ) {
        let clamped_match = match_threshold.clamp(0.45, 0.85);
        let clamped_new =
            new_speaker_threshold.clamp(0.30, (clamped_match - 0.04).clamp(0.30, 0.65));
        self.similarity_threshold = clamped_match;
        self.new_speaker_threshold = clamped_new;
        self.min_speaker_duration = min_speaker_duration.clamp(1.0, 3.5);
        self.overlap_margin = overlap_margin.clamp(0.02, 0.25);
    }

    pub fn reset(&mut self) {
        self.centroids.clear();
        self.segment_records.clear();
        self.last_active_speaker = None;
        self.next_speaker_id = 0;
    }

    #[allow(dead_code)]
    pub fn speaker_count(&self) -> usize {
        self.centroids.len()
    }

    pub fn manual_sample_count(&self, speaker_id: u32) -> usize {
        self.centroids
            .iter()
            .find(|c| c.id == speaker_id)
            .map(|c| c.manual_embeddings.len())
            .unwrap_or(0)
    }

    /// Returns the dynamic recognition threshold for a speaker profile.
    /// Speakers reinforced with manual calibration samples receive a slightly lower
    /// threshold because their centroid is high-fidelity.
    fn effective_threshold_for(&self, speaker: &SpeakerCentroid) -> f32 {
        if speaker.manual_embeddings.is_empty() {
            return self.similarity_threshold;
        }
        let bonus =
            (0.04 + 0.015 * (speaker.manual_embeddings.len().saturating_sub(1) as f32)).min(0.08);
        (self.similarity_threshold - bonus).max(self.new_speaker_threshold + 0.02)
    }

    /// Returns the best matching known speaker `(speaker_id, similarity)` without mutating state.
    pub fn best_match(&self, embedding: &[f32]) -> Option<(u32, f32)> {
        self.centroids
            .iter()
            .map(|c| (c.id, c.score_similarity(embedding)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Returns the similarity of `embedding` against a specific known speaker gallery.
    pub fn similarity_to_speaker(&self, speaker_id: u32, embedding: &[f32]) -> Option<f32> {
        self.centroids
            .iter()
            .find(|c| c.id == speaker_id)
            .map(|c| c.score_similarity(embedding))
    }

    /// Records the L2-normalized embedding associated with a finalized `TranscriptSegment`.
    /// Only high-confidence segments are admitted to the speaker gallery to prevent drift.
    pub fn register_segment_embedding(
        &mut self,
        segment_id: u64,
        speaker_id: SpeakerId,
        embedding: &[f32],
    ) {
        if embedding.is_empty() {
            return;
        }
        let mut norm_emb = embedding.to_vec();
        l2_normalize(&mut norm_emb);
        self.segment_records
            .insert(segment_id, (speaker_id, norm_emb.clone()));

        if let SpeakerId::Known(id) = speaker_id {
            let match_floor = self.similarity_threshold;
            if let Some(c) = self.centroids.iter_mut().find(|c| c.id == id) {
                if !c
                    .auto_embeddings
                    .iter()
                    .any(|(sid, _)| *sid == Some(segment_id))
                    && !c
                        .manual_embeddings
                        .iter()
                        .any(|(sid, _)| *sid == Some(segment_id))
                {
                    let sim = c.score_similarity(&norm_emb);
                    if c.auto_embeddings.is_empty() || sim >= match_floor {
                        c.update_ema(&norm_emb, Some(segment_id));
                    }
                }
            }
        }
    }

    /// Convenience wrapper advancing a synthetic timeline (primarily for unit tests).
    #[allow(dead_code)]
    pub fn assign_speaker(
        &mut self,
        embedding: &[f32],
        duration_secs: f32,
        rms_energy: f32,
        intra_segment_sim: Option<f32>,
        multi_peak_overlap: bool,
    ) -> DiarizationResult {
        let start_secs = self.last_active_speaker.map(|(_, t)| t + 0.2).unwrap_or(0.0);
        let end_secs = start_secs + duration_secs as f64;
        self.assign_speaker_at(
            embedding,
            start_secs,
            end_secs,
            duration_secs,
            rms_energy,
            intra_segment_sim,
            multi_peak_overlap,
        )
    }

    /// Evaluates a segment embedding using the 3-band policy + micro-segment protection:
    /// 1. Micro-segments `< min_speaker_duration` never enroll a new speaker; low-confidence
    ///    micro-segments attach to the immediately previous speaker if gap `< 1.0s`.
    /// 2. `sim >= match_threshold`: match known speaker and update centroid via EMA.
    /// 3. `new_speaker_threshold <= sim < match_threshold` (Grey Zone): keep active speaker
    ///    from the last `1.2s` if available, else `"Não reconhecido"`.
    /// 4. `sim < new_speaker_threshold`: create new speaker ONLY if clean VAD duration
    ///    `>= min_speaker_duration` and no voice overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn assign_speaker_at(
        &mut self,
        embedding: &[f32],
        start_secs: f64,
        end_secs: f64,
        active_speech_secs: f32,
        rms_energy: f32,
        intra_segment_sim: Option<f32>,
        multi_peak_overlap: bool,
    ) -> DiarizationResult {
        self.assign_speaker_at_with_telemetry(
            embedding,
            start_secs,
            end_secs,
            active_speech_secs,
            rms_energy,
            intra_segment_sim,
            multi_peak_overlap,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assign_speaker_at_with_telemetry(
        &mut self,
        embedding: &[f32],
        start_secs: f64,
        end_secs: f64,
        active_speech_secs: f32,
        rms_energy: f32,
        intra_segment_sim: Option<f32>,
        multi_peak_overlap: bool,
    ) -> (DiarizationResult, DiarizationTelemetry) {
        let duration_secs = ((end_secs - start_secs) as f32).max(0.0);
        let clean_speech_secs = active_speech_secs.min(duration_secs).max(0.0);

        let speaker_scores: Vec<(u32, f32)> = if embedding.is_empty() {
            Vec::new()
        } else {
            self.centroids
                .iter()
                .map(|c| (c.id, c.score_similarity(embedding)))
                .collect()
        };

        let make_telemetry = |res: &DiarizationResult,
                              decision: DiarizationDecisionKind,
                              reason: String|
         -> DiarizationTelemetry {
            DiarizationTelemetry {
                start_secs,
                end_secs,
                duration_secs,
                clean_speech_secs,
                rms_energy,
                intra_segment_sim,
                multi_peak_overlap,
                speaker_scores: speaker_scores.clone(),
                decision,
                assigned_speaker: res.speaker_id,
                confidence: res.confidence,
                reason,
            }
        };

        if embedding.is_empty() || duration_secs < self.min_segment_secs || rms_energy < 0.004 {
            let res = DiarizationResult {
                speaker_id: SpeakerId::Unrecognized,
                confidence: 0.0,
                unrecognized_reason: Some(UnrecognizedReason::ShortOrNoisy),
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::Unrecognized,
                format!(
                    "short_or_noisy (dur={duration_secs:.2}s < {:.2}s ou rms={rms_energy:.5} < 0.004)",
                    self.min_segment_secs
                ),
            );
            return (res, tel);
        }

        // Sub-window divergence + multi-peak energy instability indicates overlapping speech.
        // Without acoustic collision bursts, tolerate normal prosody/question inflection down to 0.30.
        if let Some(intra) = intra_segment_sim {
            if intra < 0.30 || (multi_peak_overlap && intra < 0.48) {
                let res = DiarizationResult {
                    speaker_id: SpeakerId::Unrecognized,
                    confidence: intra,
                    unrecognized_reason: Some(UnrecognizedReason::OverlappingSpeech),
                };
                let tel = make_telemetry(
                    &res,
                    DiarizationDecisionKind::Unrecognized,
                    format!("overlap_intra (intra_sim={intra:.3}, multi_peak={multi_peak_overlap})"),
                );
                return (res, tel);
            }
        }

        // Micro-segment protection: < min_speaker_duration can NEVER create a new participant.
        let is_micro = clean_speech_secs < self.min_speaker_duration
            || duration_secs < self.min_speaker_duration;

        if self.centroids.is_empty() {
            let consistent = intra_segment_sim.map(|s| s >= 0.35).unwrap_or(true);
            if !is_micro && consistent && !multi_peak_overlap {
                let id = self.enroll_new(embedding);
                self.last_active_speaker = Some((id, end_secs));
                let res = DiarizationResult {
                    speaker_id: SpeakerId::Known(id),
                    confidence: 1.0,
                    unrecognized_reason: None,
                };
                let tel = make_telemetry(
                    &res,
                    DiarizationDecisionKind::NewSpeaker,
                    format!(
                        "primeiro_participante_inscrito (clean={clean_speech_secs:.2}s >= {:.2}s)",
                        self.min_speaker_duration
                    ),
                );
                return (res, tel);
            }
            let res = DiarizationResult {
                speaker_id: SpeakerId::Unrecognized,
                confidence: 0.0,
                unrecognized_reason: Some(UnrecognizedReason::ShortOrNoisy),
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::Unrecognized,
                format!(
                    "sem_participantes_ativos_e_micro_ou_inconsistente (clean={clean_speech_secs:.2}s, consistent={consistent}, overlap={multi_peak_overlap})"
                ),
            );
            return (res, tel);
        }

        let mut scored: Vec<(usize, f32)> = speaker_scores
            .iter()
            .enumerate()
            .map(|(idx, &(_, sim))| (idx, sim))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (best_idx, best_sim) = scored[0];
        let best_id = self.centroids[best_idx].id;
        let second_sim = scored.get(1).map(|x| x.1).unwrap_or(-1.0);
        let effective_match = self.effective_threshold_for(&self.centroids[best_idx]);

        if scored.len() >= 2 && best_sim >= self.new_speaker_threshold {
            let margin = best_sim - second_sim;
            if margin < self.overlap_margin {
                let res = DiarizationResult {
                    speaker_id: SpeakerId::Unrecognized,
                    confidence: best_sim,
                    unrecognized_reason: Some(UnrecognizedReason::LowCentroidMargin(margin)),
                };
                let tel = make_telemetry(
                    &res,
                    DiarizationDecisionKind::Unrecognized,
                    format!(
                        "margem_baixa_overlap (best_id={best_id} sim={best_sim:.3}, 2nd={second_sim:.3}, margin={margin:.3} < {:.3})",
                        self.overlap_margin
                    ),
                );
                return (res, tel);
            }
        }

        if is_micro {
            if best_sim >= effective_match {
                if duration_secs >= 0.90 {
                    self.update_centroid_ema(best_idx, embedding);
                }
                self.last_active_speaker = Some((best_id, end_secs));
                let res = DiarizationResult {
                    speaker_id: SpeakerId::Known(best_id),
                    confidence: best_sim,
                    unrecognized_reason: None,
                };
                let tel = make_telemetry(
                    &res,
                    DiarizationDecisionKind::Match,
                    format!(
                        "micro_match (best_id={best_id} sim={best_sim:.3} >= eff_match={effective_match:.3})"
                    ),
                );
                return (res, tel);
            }
            if let Some((prev_id, prev_end)) = self.last_active_speaker {
                let gap = (start_secs - prev_end).max(0.0);
                // Only bridge micro-segments onto the previous speaker if similarity isn't
                // blatantly orthogonal to the active voice (or too brief < 0.8s to trust embeddings).
                if gap < MICRO_SEGMENT_PREV_GAP_SECS && (best_sim >= 0.25 || clean_speech_secs < 0.80) {
                    self.last_active_speaker = Some((prev_id, end_secs));
                    let res = DiarizationResult {
                        speaker_id: SpeakerId::Known(prev_id),
                        confidence: best_sim.max(0.0),
                        unrecognized_reason: None,
                    };
                    let tel = make_telemetry(
                        &res,
                        DiarizationDecisionKind::GreyZone,
                        format!(
                            "micro_continuidade_anterior (prev_id={prev_id}, gap={gap:.2}s < {MICRO_SEGMENT_PREV_GAP_SECS:.2}s, best_sim={best_sim:.3})"
                        ),
                    );
                    return (res, tel);
                }
            }
            let res = DiarizationResult {
                speaker_id: SpeakerId::Unrecognized,
                confidence: best_sim,
                unrecognized_reason: Some(UnrecognizedReason::ShortOrNoisy),
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::Unrecognized,
                format!(
                    "micro_segmento_sem_match (clean={clean_speech_secs:.2}s < {:.2}s, best_sim={best_sim:.3})",
                    self.min_speaker_duration
                ),
            );
            return (res, tel);
        }

        // Band 1: sim >= match_threshold -> match speaker and update centroid via EMA
        if best_sim >= effective_match {
            self.update_centroid_ema(best_idx, embedding);
            self.last_active_speaker = Some((best_id, end_secs));
            let res = DiarizationResult {
                speaker_id: SpeakerId::Known(best_id),
                confidence: best_sim,
                unrecognized_reason: None,
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::Match,
                format!(
                    "band1_match (best_id={best_id}, sim={best_sim:.3} >= eff_match={effective_match:.3}, 2nd={second_sim:.3})"
                ),
            );
            return (res, tel);
        }

        // Band 2: new_speaker_threshold <= sim < match_threshold (Grey Zone) -> NEVER enroll new speaker
        if best_sim >= self.new_speaker_threshold {
            if let Some((active_id, active_end)) = self.last_active_speaker {
                let gap = (start_secs - active_end).max(0.0);
                if gap <= GREY_ZONE_ACTIVE_WINDOW_SECS {
                    self.last_active_speaker = Some((active_id, end_secs));
                    let sim_to_active = self
                        .similarity_to_speaker(active_id, embedding)
                        .unwrap_or(best_sim);
                    let res = DiarizationResult {
                        speaker_id: SpeakerId::Known(active_id),
                        confidence: sim_to_active.max(best_sim),
                        unrecognized_reason: None,
                    };
                    let tel = make_telemetry(
                        &res,
                        DiarizationDecisionKind::GreyZone,
                        format!(
                            "zona_cinzenta_mantido_ativo (active_id={active_id}, gap={gap:.2}s <= {GREY_ZONE_ACTIVE_WINDOW_SECS:.2}s, best_id={best_id} sim={best_sim:.3}, sim_to_active={sim_to_active:.3})"
                        ),
                    );
                    return (res, tel);
                }
            }
            let res = DiarizationResult {
                speaker_id: SpeakerId::Unrecognized,
                confidence: best_sim,
                unrecognized_reason: Some(UnrecognizedReason::LowSimilarity(best_sim)),
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::GreyZone,
                format!(
                    "zona_cinzenta_sem_falante_recente (best_id={best_id}, sim={best_sim:.3} em [{:.3}, {effective_match:.3}))",
                    self.new_speaker_threshold
                ),
            );
            return (res, tel);
        }

        // Band 3: sim < new_speaker_threshold -> enroll new speaker ONLY if clean VAD speech
        // duration >= min_speaker_duration and there is no overlapping speech.
        let consistent = intra_segment_sim.map(|s| s >= 0.35).unwrap_or(true);
        if clean_speech_secs >= self.min_speaker_duration && consistent && !multi_peak_overlap {
            let id = self.enroll_new(embedding);
            self.last_active_speaker = Some((id, end_secs));
            let res = DiarizationResult {
                speaker_id: SpeakerId::Known(id),
                confidence: 1.0 - best_sim.max(0.0),
                unrecognized_reason: None,
            };
            let tel = make_telemetry(
                &res,
                DiarizationDecisionKind::NewSpeaker,
                format!(
                    "band3_novo_participante (novo_id={id}, max_sim={best_sim:.3} < {:.3}, clean={clean_speech_secs:.2}s, intra={intra_segment_sim:?})",
                    self.new_speaker_threshold
                ),
            );
            return (res, tel);
        }

        let res = DiarizationResult {
            speaker_id: SpeakerId::Unrecognized,
            confidence: best_sim,
            unrecognized_reason: Some(if multi_peak_overlap || !consistent {
                UnrecognizedReason::OverlappingSpeech
            } else {
                UnrecognizedReason::LowSimilarity(best_sim)
            }),
        };
        let tel = make_telemetry(
            &res,
            DiarizationDecisionKind::Unrecognized,
            format!(
                "band3_bloqueado (max_sim={best_sim:.3} < {:.3}, clean={clean_speech_secs:.2}s, consistent={consistent}, overlap={multi_peak_overlap})",
                self.new_speaker_threshold
            ),
        );
        (res, tel)
    }

    /// Calibrates speaker centroids from a manual human-in-the-loop assignment.
    /// Inserts the segment's embedding into `manual_embeddings` for `new_speaker_id`
    /// with 3.0x weight, removes it from any previous speaker, and recalculates
    /// L2-normalized centroids immediately.
    pub fn calibrate_from_manual_assignment(
        &mut self,
        segment_id: u64,
        new_speaker_id: SpeakerId,
    ) {
        let existing_emb = self
            .segment_records
            .get(&segment_id)
            .map(|(_, emb)| emb.clone());

        let mut modified_empty_ids = Vec::new();
        for c in &mut self.centroids {
            let before_len = c.auto_embeddings.len() + c.manual_embeddings.len();
            c.auto_embeddings.retain(|(sid, _)| *sid != Some(segment_id));
            c.manual_embeddings
                .retain(|(sid, _)| *sid != Some(segment_id));
            let after_len = c.auto_embeddings.len() + c.manual_embeddings.len();
            if after_len != before_len && !c.recompute_centroid() {
                modified_empty_ids.push(c.id);
            }
        }
        if !modified_empty_ids.is_empty() {
            self.centroids
                .retain(|c| !modified_empty_ids.contains(&c.id));
        }

        if let SpeakerId::Known(target_id) = new_speaker_id {
            self.next_speaker_id = self.next_speaker_id.max(target_id + 1);
            if let Some(emb) = existing_emb.clone() {
                if let Some(c) = self.centroids.iter_mut().find(|c| c.id == target_id) {
                    c.manual_embeddings.push((Some(segment_id), emb));
                    c.recompute_centroid();
                } else {
                    let mut c = SpeakerCentroid {
                        id: target_id,
                        centroid: emb.clone(),
                        ema_centroid: Vec::new(),
                        auto_embeddings: Vec::new(),
                        manual_embeddings: vec![(Some(segment_id), emb)],
                        utterance_count: 1,
                    };
                    c.recompute_centroid();
                    self.centroids.push(c);
                }
            }
        }

        if let Some(emb) = existing_emb {
            self.segment_records
                .insert(segment_id, (new_speaker_id, emb));
        }
    }

    /// Merges speaker `source_id` into `target_id`, absorbing all of `source_id`'s
    /// embeddings into `target_id` with reinforced `3.0x` manual weight, removing
    /// `source_id`'s centroid, and updating segment ownership records.
    pub fn merge_speakers(&mut self, source_id: u32, target_id: u32) {
        if source_id == target_id {
            return;
        }
        self.next_speaker_id = self.next_speaker_id.max(target_id + 1);

        let src_pos = self.centroids.iter().position(|c| c.id == source_id);
        let mut absorbed: Vec<(Option<u64>, Vec<f32>)> = Vec::new();
        if let Some(pos) = src_pos {
            let src_c = self.centroids.remove(pos);
            absorbed.extend(src_c.manual_embeddings);
            absorbed.extend(src_c.auto_embeddings);
        }

        for (sid, emb) in self.segment_records.values_mut() {
            if *sid == SpeakerId::Known(source_id) {
                *sid = SpeakerId::Known(target_id);
                if absorbed.is_empty() {
                    absorbed.push((None, emb.clone()));
                }
            }
        }

        if let Some((active_id, _)) = self.last_active_speaker.as_mut() {
            if *active_id == source_id {
                *active_id = target_id;
            }
        }

        if absorbed.is_empty() {
            return;
        }

        if let Some(target_c) = self.centroids.iter_mut().find(|c| c.id == target_id) {
            for (seg_opt, emb) in absorbed {
                if let Some(seg_id) = seg_opt {
                    if target_c
                        .manual_embeddings
                        .iter()
                        .any(|(id, _)| *id == Some(seg_id))
                    {
                        continue;
                    }
                    target_c
                        .auto_embeddings
                        .retain(|(id, _)| *id != Some(seg_id));
                }
                target_c.manual_embeddings.push((seg_opt, emb));
            }
            target_c.recompute_centroid();
        } else {
            let first = absorbed[0].1.clone();
            let mut target_c = SpeakerCentroid {
                id: target_id,
                centroid: first,
                ema_centroid: Vec::new(),
                auto_embeddings: Vec::new(),
                manual_embeddings: absorbed,
                utterance_count: 1,
            };
            target_c.recompute_centroid();
            self.centroids.push(target_c);
        }
    }

    /// Retroactively scans all `"Não reconhecido"` segments (excluding those manually
    /// marked as unrecognized) and resolves any segment whose embedding now meets the
    /// calibrated threshold and centroid margin. Returns the number of resolved segments.
    pub fn reclassify_unrecognized_segments(
        &mut self,
        segments: &mut [TranscriptSegment],
    ) -> usize {
        if self.centroids.is_empty() {
            return 0;
        }

        let mut resolved = 0usize;
        for seg in segments.iter_mut() {
            if !seg.speaker_id.is_unrecognized()
                || seg.unrecognized_reason == Some(UnrecognizedReason::Manual)
            {
                continue;
            }
            let Some(emb) = seg.embedding.as_ref() else {
                continue;
            };
            if emb.is_empty() {
                continue;
            }

            let mut scored: Vec<(usize, f32)> = self
                .centroids
                .iter()
                .enumerate()
                .map(|(idx, c)| (idx, c.score_similarity(emb)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));

            let (best_idx, best_sim) = scored[0];
            let second_sim = scored.get(1).map(|x| x.1).unwrap_or(-1.0);
            let eff_thresh = self.effective_threshold_for(&self.centroids[best_idx]);

            if best_sim < eff_thresh {
                continue;
            }
            if scored.len() >= 2 && (best_sim - second_sim) < self.overlap_margin {
                continue;
            }

            let matched_id = self.centroids[best_idx].id;
            seg.speaker_id = SpeakerId::Known(matched_id);
            seg.confidence = best_sim;
            seg.unrecognized_reason = None;
            seg.auto_resolved_after_calibration = true;

            let mut norm_emb = emb.clone();
            l2_normalize(&mut norm_emb);
            self.segment_records
                .insert(seg.id, (SpeakerId::Known(matched_id), norm_emb.clone()));
            if let Some(c) = self.centroids.iter_mut().find(|c| c.id == matched_id) {
                if !c.auto_embeddings.iter().any(|(sid, _)| *sid == Some(seg.id)) {
                    c.update_ema(&norm_emb, Some(seg.id));
                }
            }
            resolved += 1;
        }

        resolved
    }

    fn enroll_new(&mut self, embedding: &[f32]) -> u32 {
        let mut norm_emb = embedding.to_vec();
        l2_normalize(&mut norm_emb);
        let id = self.next_speaker_id;
        self.next_speaker_id += 1;
        self.centroids.push(SpeakerCentroid {
            id,
            centroid: norm_emb.clone(),
            ema_centroid: norm_emb.clone(),
            auto_embeddings: vec![(None, norm_emb)],
            manual_embeddings: Vec::new(),
            utterance_count: 1,
        });
        id
    }

    fn update_centroid_ema(&mut self, idx: usize, embedding: &[f32]) {
        let mut norm_emb = embedding.to_vec();
        l2_normalize(&mut norm_emb);
        self.centroids[idx].update_ema(&norm_emb, None);
    }
}

/// Streaming Speaker Change Detector operating on `1.8s` sliding micro-windows
/// with `0.4s` hop (`28,800` / `6,400` samples @ 16 kHz) and `0.8s` (2-step) hysteresis.
#[derive(Debug, Clone)]
pub struct StreamingScd {
    pub continuity_threshold: f32,
    pub required_consecutive: usize,
    turn_centroid: Option<Vec<f32>>,
    consecutive_drops: usize,
    first_drop_win_start: Option<usize>,
    first_drop_emb: Option<Vec<f32>>,
    current_turn_start_sample: Option<u64>,
    last_seen_len: usize,
}

impl Default for StreamingScd {
    fn default() -> Self {
        Self::new(SCD_CONTINUITY_THRESHOLD, SCD_REQUIRED_CONSECUTIVE_STEPS)
    }
}

impl StreamingScd {
    pub fn new(continuity_threshold: f32, required_consecutive: usize) -> Self {
        Self {
            continuity_threshold: continuity_threshold.clamp(0.45, 0.85),
            required_consecutive: required_consecutive.max(2),
            turn_centroid: None,
            consecutive_drops: 0,
            first_drop_win_start: None,
            first_drop_emb: None,
            current_turn_start_sample: None,
            last_seen_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.turn_centroid = None;
        self.consecutive_drops = 0;
        self.first_drop_win_start = None;
        self.first_drop_emb = None;
        self.current_turn_start_sample = None;
        self.last_seen_len = 0;
    }

    pub fn sync_turn(&mut self, active_start_sample: u64, active_len: usize) {
        if let Some(prev_start) = self.current_turn_start_sample {
            if prev_start != active_start_sample || active_len < self.last_seen_len {
                self.reset();
            }
        }
        self.current_turn_start_sample = Some(active_start_sample);
        self.last_seen_len = active_len;
    }

    /// Evaluates a `1.8s` micro-window `[win_start .. win_start + SCD_WINDOW_SAMPLES]`
    /// inside `active_samples`. Returns `Some(cut_offset_samples)` only when a consistent
    /// speaker change across `required_consecutive` steps (`2 * 0.4s = 0.8s`) is confirmed.
    pub fn evaluate_window(
        &mut self,
        active_samples: &[f32],
        win_start: usize,
        win_emb: &[f32],
        tracker: &SpeakerTracker,
    ) -> Option<usize> {
        let win_end = (win_start + SCD_WINDOW_SAMPLES).min(active_samples.len());
        if win_end <= win_start {
            return None;
        }
        let rms = crate::audio::capture::compute_rms(&active_samples[win_start..win_end]);
        if rms < 0.004 || win_emb.is_empty() {
            return None;
        }

        let Some(turn_cent) = self.turn_centroid.as_mut() else {
            self.turn_centroid = Some(win_emb.to_vec());
            return None;
        };

        let sim_turn = cosine_similarity(win_emb, turn_cent);

        // Also detect transition if active turn matched known speaker A,
        // and the new micro-window strongly matches a DIFFERENT known speaker B.
        let known_switch = if let (Some((id_turn, sim_t)), Some((id_win, sim_w))) = (
            tracker.best_match(turn_cent),
            tracker.best_match(win_emb),
        ) {
            if id_turn != id_win
                && sim_t >= tracker.similarity_threshold
                && sim_w >= tracker.similarity_threshold
            {
                let sim_win_to_turn_spk = tracker
                    .similarity_to_speaker(id_turn, win_emb)
                    .unwrap_or(sim_turn);
                (sim_w - sim_win_to_turn_spk) >= tracker.overlap_margin
            } else {
                false
            }
        } else {
            false
        };

        let unknown_drop_threshold = (self.continuity_threshold - 0.08).clamp(0.42, 0.56);
        let is_divergent = sim_turn < unknown_drop_threshold || known_switch;
        if !is_divergent {
            self.consecutive_drops = 0;
            self.first_drop_win_start = None;
            self.first_drop_emb = None;
            let alpha = 0.15f32;
            for (c, &x) in turn_cent.iter_mut().zip(win_emb.iter()) {
                *c = (1.0 - alpha) * *c + alpha * x;
            }
            l2_normalize(turn_cent);
            return None;
        }

        if self.consecutive_drops == 0 {
            self.consecutive_drops = 1;
            self.first_drop_win_start = Some(win_start);
            self.first_drop_emb = Some(win_emb.to_vec());
            return None;
        }

        // Verify consecutive divergence windows belong to a coherent new voice
        let consistent_new_voice = self
            .first_drop_emb
            .as_ref()
            .map(|e| cosine_similarity(win_emb, e) >= 0.55)
            .unwrap_or(true);

        if !consistent_new_voice {
            self.consecutive_drops = 1;
            self.first_drop_win_start = Some(win_start);
            self.first_drop_emb = Some(win_emb.to_vec());
            return None;
        }

        self.consecutive_drops += 1;
        if self.consecutive_drops < self.required_consecutive {
            return None;
        }

        let drop_start = self.first_drop_win_start.unwrap_or(win_start);
        let min_prefix = (SCD_WINDOW_SAMPLES / 2).max(14_400);
        let min_rem = SCD_HOP_SAMPLES;
        let search_lo = (drop_start + SCD_WINDOW_SAMPLES / 3).max(min_prefix);
        let search_hi = (drop_start + SCD_WINDOW_SAMPLES.saturating_sub(SCD_HOP_SAMPLES / 2))
            .min(active_samples.len().saturating_sub(min_rem));
        let cut_offset = if search_hi > search_lo + 320 {
            refine_cut_to_energy_dip(active_samples, search_lo, search_hi)
        } else {
            (drop_start + SCD_WINDOW_SAMPLES / 2).clamp(
                min_prefix.min(active_samples.len() / 2),
                active_samples.len().saturating_sub(min_rem).max(min_prefix.min(active_samples.len() / 2)),
            )
        };

        if cut_offset >= min_prefix && active_samples.len().saturating_sub(cut_offset) >= min_rem {
            self.reset();
            Some(cut_offset)
        } else {
            None
        }
    }
}

/// Finds the 20ms frame with minimum RMS energy within `[start_sample .. end_sample)`
/// to snap turn splits cleanly onto natural micro-pauses or word boundaries.
fn refine_cut_to_energy_dip(samples: &[f32], start_sample: usize, end_sample: usize) -> usize {
    const WIN: usize = 320; // 20 ms
    let lo = start_sample.min(samples.len());
    let hi = end_sample.min(samples.len());
    if hi <= lo + WIN {
        return lo + (hi.saturating_sub(lo)) / 2;
    }

    let mut best_pos = lo + (hi - lo) / 2;
    let mut best_rms = f32::INFINITY;
    let mut pos = lo;
    while pos + WIN <= hi {
        let rms = crate::audio::capture::compute_rms(&samples[pos..pos + WIN]);
        if rms < best_rms {
            best_rms = rms;
            best_pos = pos + WIN / 2;
        }
        pos += WIN / 2;
    }
    best_pos
}

/// Full speaker diarizer combining `SpeakerEmbedder` (ONNX), stabilized sliding-window
/// Speaker Change Detection, overlap signal analysis, and shared `SpeakerTracker`.
pub struct SpeakerDiarizer {
    embedder: SpeakerEmbedder,
    pub tracker: Arc<RwLock<SpeakerTracker>>,
    pub scd: StreamingScd,
}

impl SpeakerDiarizer {
    pub fn load_with_shared_tracker(
        env: &Environment,
        model_path: &Path,
        tracker: Arc<RwLock<SpeakerTracker>>,
    ) -> Result<Self> {
        let embedder = SpeakerEmbedder::load(env, model_path)?;
        let continuity = tracker.read().similarity_threshold;
        Ok(Self {
            embedder,
            tracker,
            scd: StreamingScd::new(continuity, SCD_REQUIRED_CONSECUTIVE_STEPS),
        })
    }

    pub fn io_summary(&self) -> String {
        self.embedder.io_summary()
    }

    pub fn update_thresholds(
        &mut self,
        match_threshold: f32,
        new_speaker_threshold: f32,
        min_speaker_duration: f32,
        overlap_margin: f32,
    ) {
        let mut tracker = self.tracker.write();
        tracker.update_preferences(
            match_threshold,
            new_speaker_threshold,
            min_speaker_duration,
            overlap_margin,
        );
        self.scd.continuity_threshold = tracker.similarity_threshold;
    }

    pub fn reset(&mut self) {
        self.tracker.write().reset();
        self.scd.reset();
    }

    /// Evaluates the latest `1.8s` sliding micro-window on an active VAD buffer and
    /// returns `Some(cut_offset_samples)` when a speaker change inflection is confirmed.
    pub fn evaluate_streaming_scd(&mut self, active_samples: &[f32]) -> Result<Option<usize>> {
        if active_samples.len() < SCD_WINDOW_SAMPLES {
            return Ok(None);
        }
        let win_start = active_samples.len() - SCD_WINDOW_SAMPLES;
        let window = &active_samples[win_start..];
        let active_len = SpeakerEmbedder::conditioned_active_len(window);
        if active_len < TARGET_SAMPLE_RATE as usize || crate::audio::capture::compute_rms(window) < 0.004 {
            return Ok(None);
        }
        let win_emb = self.embedder.extract_embedding(window)?;
        let tracker = self.tracker.read();
        self.scd.continuity_threshold = tracker.similarity_threshold;
        Ok(self
            .scd
            .evaluate_window(active_samples, win_start, &win_emb, &tracker))
    }

    /// Evaluates streaming SCD bound to `active_start_sample` so silence-terminated VAD segments
    /// automatically reset the turn baseline cleanly.
    pub fn evaluate_streaming_scd_at(
        &mut self,
        active_start_sample: u64,
        active_samples: &[f32],
    ) -> Result<Option<usize>> {
        self.scd.sync_turn(active_start_sample, active_samples.len());
        self.evaluate_streaming_scd(active_samples)
    }

    /// Scans a completed VAD segment with `1.8s` windows and `0.4s` hop to detect
    /// any residual speaker-change inflection point not yet split during streaming.
    pub fn find_internal_split_point(&mut self, samples_16k: &[f32]) -> Result<Option<usize>> {
        if samples_16k.len() < SCD_WINDOW_SAMPLES + SCD_HOP_SAMPLES {
            return Ok(None);
        }
        let continuity = self.tracker.read().similarity_threshold;
        let mut local_scd = StreamingScd::new(continuity, SCD_REQUIRED_CONSECUTIVE_STEPS);
        let mut win_start = 0usize;
        while win_start + SCD_WINDOW_SAMPLES <= samples_16k.len() {
            let window = &samples_16k[win_start..win_start + SCD_WINDOW_SAMPLES];
            if SpeakerEmbedder::conditioned_active_len(window) >= TARGET_SAMPLE_RATE as usize
                && crate::audio::capture::compute_rms(window) >= 0.004
            {
                let win_emb = self.embedder.extract_embedding(window)?;
                let tracker = self.tracker.read();
                if let Some(cut) =
                    local_scd.evaluate_window(samples_16k, win_start, &win_emb, &tracker)
                {
                    return Ok(Some(cut));
                }
            }
            win_start += SCD_HOP_SAMPLES;
        }
        Ok(None)
    }

    /// Diarizes a single-turn segment with timing & clean VAD-speech duration metadata and
    /// returns both the `DiarizationResult` and its L2-normalized embedding.
    pub fn identify_segment_with_embedding(
        &mut self,
        samples_16k: &[f32],
        start_secs: f64,
        end_secs: f64,
        active_speech_secs: f32,
    ) -> Result<(DiarizationResult, Option<Vec<f32>>)> {
        let (res, _tel, emb) = self.identify_segment_with_telemetry(
            samples_16k,
            start_secs,
            end_secs,
            active_speech_secs,
        )?;
        Ok((res, emb))
    }

    /// Diarizes a single-turn segment and returns full similarity/decision telemetry alongside
    /// the embedding vector.
    pub fn identify_segment_with_telemetry(
        &mut self,
        samples_16k: &[f32],
        start_secs: f64,
        end_secs: f64,
        active_speech_secs: f32,
    ) -> Result<(DiarizationResult, DiarizationTelemetry, Option<Vec<f32>>)> {
        let duration_secs = ((end_secs - start_secs) as f32)
            .max(samples_16k.len() as f32 / TARGET_SAMPLE_RATE as f32);
        let clean_speech_secs = active_speech_secs.min(duration_secs).max(0.0);
        let rms = crate::audio::capture::compute_rms(samples_16k);
        let tracker_min = self.tracker.read().min_segment_secs;

        if duration_secs < tracker_min || rms < 0.004 {
            let res = DiarizationResult {
                speaker_id: SpeakerId::Unrecognized,
                confidence: 0.0,
                unrecognized_reason: Some(UnrecognizedReason::ShortOrNoisy),
            };
            let tel = DiarizationTelemetry {
                start_secs,
                end_secs,
                duration_secs,
                clean_speech_secs,
                rms_energy: rms,
                intra_segment_sim: None,
                multi_peak_overlap: false,
                speaker_scores: Vec::new(),
                decision: DiarizationDecisionKind::Unrecognized,
                assigned_speaker: SpeakerId::Unrecognized,
                confidence: 0.0,
                reason: format!(
                    "pre_filter_short_or_quiet (dur={duration_secs:.2}s < {tracker_min:.2}s ou rms={rms:.5} < 0.004)"
                ),
            };
            return Ok((res, tel, None));
        }

        let multi_peak_overlap = detect_multi_peak_energy_bursts(samples_16k);
        let full_emb = self.embedder.extract_embedding(samples_16k)?;

        let mut intra_sim = None;
        if samples_16k.len() >= (TARGET_SAMPLE_RATE as usize * 16) / 5
            && clean_speech_secs >= 2.6
        {
            let mid = samples_16k.len() / 2;
            let first_half = &samples_16k[..mid];
            let second_half = &samples_16k[mid..];
            let active_a = SpeakerEmbedder::conditioned_active_len(first_half);
            let active_b = SpeakerEmbedder::conditioned_active_len(second_half);

            if active_a >= (TARGET_SAMPLE_RATE as usize * 6) / 5
                && active_b >= (TARGET_SAMPLE_RATE as usize * 6) / 5
            {
                let emb_a = self.embedder.extract_embedding(first_half)?;
                let emb_b = self.embedder.extract_embedding(second_half)?;
                intra_sim = Some(cosine_similarity(&emb_a, &emb_b));
            }
        }

        let (res, tel) = self.tracker.write().assign_speaker_at_with_telemetry(
            &full_emb,
            start_secs,
            end_secs,
            active_speech_secs,
            rms,
            intra_sim,
            multi_peak_overlap,
        );
        Ok((res, tel, Some(full_emb)))
    }
}

/// Analyzes active 20ms speech frame RMS envelope for severe collision / clipping energy spikes.
/// Normal syllable stress peaks up to ~3.5x active median RMS are tolerated cleanly; only extreme
/// chaotic collisions (`> 4.5x` active median across >= 4 separated peaks) are flagged.
pub fn detect_multi_peak_energy_bursts(samples_16k: &[f32]) -> bool {
    const WIN: usize = 320; // 20 ms
    if samples_16k.len() < WIN * 15 {
        return false;
    }

    let frame_rms: Vec<f32> = samples_16k
        .chunks_exact(WIN)
        .map(crate::audio::capture::compute_rms)
        .collect();

    let mut active: Vec<f32> = frame_rms.iter().copied().filter(|&r| r >= 0.008).collect();
    if active.len() < 10 {
        return false;
    }
    active.sort_by(|a, b| a.total_cmp(b));
    let median_active = active[active.len() / 2].max(0.01);

    let spike_threshold = median_active * 4.5;
    let mut high_peaks = 0usize;
    let mut last_peak_idx = 0usize;
    for i in 1..(frame_rms.len() - 1) {
        if frame_rms[i] > spike_threshold
            && frame_rms[i] > frame_rms[i - 1]
            && frame_rms[i] >= frame_rms[i + 1]
            && i.saturating_sub(last_peak_idx) >= 5
        {
            high_peaks += 1;
            last_peak_idx = i;
        }
    }

    high_peaks >= 4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(dims: usize, dominant_idx: usize, noise: f32) -> Vec<f32> {
        let mut v = vec![noise; dims];
        v[dominant_idx] = 1.0;
        l2_normalize(&mut v);
        v
    }

    #[test]
    fn enrolls_sequential_speakers_and_matches_known() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let spk_a = unit_vec(16, 0, 0.02);
        let spk_b = unit_vec(16, 5, 0.02);

        let r1 = tracker.assign_speaker(&spk_a, 2.0, 0.05, Some(0.92), false);
        assert_eq!(r1.speaker_id, SpeakerId::Known(0));

        let r2 = tracker.assign_speaker(&spk_b, 2.1, 0.05, Some(0.90), false);
        assert_eq!(r2.speaker_id, SpeakerId::Known(1));

        let mut spk_a_variant = unit_vec(16, 0, 0.05);
        spk_a_variant[1] = 0.2;
        l2_normalize(&mut spk_a_variant);
        let r3 = tracker.assign_speaker(&spk_a_variant, 2.0, 0.05, Some(0.88), false);
        assert_eq!(r3.speaker_id, SpeakerId::Known(0));
    }

    #[test]
    fn rejects_low_similarity_ambiguity_and_overlap_as_unrecognized() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let spk_a = unit_vec(16, 0, 0.0);
        let spk_b = unit_vec(16, 1, 0.0);

        assert_eq!(
            tracker
                .assign_speaker_at(&spk_a, 0.0, 2.0, 2.0, 0.05, Some(0.9), false)
                .speaker_id,
            SpeakerId::Known(0)
        );
        assert_eq!(
            tracker
                .assign_speaker_at(&spk_b, 2.5, 4.5, 2.0, 0.05, Some(0.9), false)
                .speaker_id,
            SpeakerId::Known(1)
        );

        // 1. Overlapping mixture halfway between A and B -> low centroid margin -> Unrecognized
        let mut mixed = vec![0.0f32; 16];
        mixed[0] = 0.707;
        mixed[1] = 0.707;
        l2_normalize(&mut mixed);
        let r_mix = tracker.assign_speaker_at(&mixed, 5.0, 7.0, 2.0, 0.05, Some(0.85), false);
        assert_eq!(r_mix.speaker_id, SpeakerId::Unrecognized);
        assert!(matches!(
            r_mix.unrecognized_reason,
            Some(UnrecognizedReason::LowCentroidMargin(_))
        ));

        // 2. Intra-segment divergence (crosstalk) -> Unrecognized
        let r_cross = tracker.assign_speaker_at(&spk_a, 7.5, 9.5, 2.0, 0.05, Some(0.40), true);
        assert_eq!(r_cross.speaker_id, SpeakerId::Unrecognized);
        assert_eq!(
            r_cross.unrecognized_reason,
            Some(UnrecognizedReason::OverlappingSpeech)
        );

        // 3. Gray-zone similarity (0.45..0.62, here ~0.58) AFTER a long silence (> 1.2s) -> Unrecognized
        let mut gray = vec![0.0f32; 16];
        gray[0] = 0.58;
        gray[8] = (1.0f32 - 0.58 * 0.58).sqrt();
        let r_gray = tracker.assign_speaker_at(&gray, 8.0, 10.0, 2.0, 0.05, Some(0.85), false);
        assert_eq!(r_gray.speaker_id, SpeakerId::Unrecognized);
        assert!(matches!(
            r_gray.unrecognized_reason,
            Some(UnrecognizedReason::LowSimilarity(_))
        ));
    }

    #[test]
    fn streaming_scd_splits_at_inflection_after_two_consecutive_steps() {
        let tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let mut scd = StreamingScd::new(0.62, 2);

        // 4.6 seconds of audio (73,600 samples) with a brief energy dip at 2.6s (sample 41,600)
        let mut audio = vec![0.08f32; 73_600];
        for s in &mut audio[41_200..42_000] {
            *s = 0.005;
        }

        let spk_a = unit_vec(16, 0, 0.01);
        let spk_b = unit_vec(16, 7, 0.01);

        // 1.8s windows advancing by 0.4s (6,400 samples) during Speaker A's turn
        for step in 0..=4 {
            let win_start = step * SCD_HOP_SAMPLES;
            let cut = scd.evaluate_window(&audio, win_start, &spk_a, &tracker);
            assert!(cut.is_none(), "Should not cut during Speaker A turn");
        }

        // Step 5 (2.0s..3.8s) -> first divergence step (< 0.62) must NOT split yet
        let cut_step5 = scd.evaluate_window(&audio, 5 * SCD_HOP_SAMPLES, &spk_b, &tracker);
        assert!(cut_step5.is_none(), "Must wait for 2 consecutive steps (0.8s)");

        // Step 6 (2.4s..4.2s) -> 2nd consecutive divergence step (0.8s) -> confirms cut!
        let cut_step6 = scd.evaluate_window(&audio, 6 * SCD_HOP_SAMPLES, &spk_b, &tracker);
        let cut_offset = cut_step6.expect("2nd consecutive divergent window should trigger split");
        assert!(
            (cut_offset as isize - 41_600).abs() <= 4_000,
            "cut_offset={cut_offset} expected near 41,600"
        );
    }

    #[test]
    fn manual_calibration_weights_3x_moves_speaker_and_retroactively_resolves() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let spk_a = unit_vec(16, 0, 0.0);
        let mut spk_a_shifted = vec![0.0f32; 16];
        spk_a_shifted[0] = 0.59;
        spk_a_shifted[2] = (1.0f32 - 0.59 * 0.59).sqrt();
        l2_normalize(&mut spk_a_shifted);

        // Enroll speaker 0 with initial spk_a
        let r1 = tracker.assign_speaker_at(&spk_a, 0.0, 2.0, 2.0, 0.05, Some(0.95), false);
        assert_eq!(r1.speaker_id, SpeakerId::Known(0));
        tracker.register_segment_embedding(1, SpeakerId::Known(0), &spk_a);

        // Segment 2 at t=5.0s (> 1.2s gap) with grey-zone similarity 0.59 -> Unrecognized initially
        let r_unrec1 =
            tracker.assign_speaker_at(&spk_a_shifted, 5.0, 7.0, 2.0, 0.05, Some(0.90), false);
        assert_eq!(r_unrec1.speaker_id, SpeakerId::Unrecognized);
        tracker.register_segment_embedding(2, SpeakerId::Unrecognized, &spk_a_shifted);

        let mut segments = vec![
            TranscriptSegment {
                id: 1,
                start_secs: 0.0,
                end_secs: 2.0,
                speaker_id: SpeakerId::Known(0),
                confidence: 1.0,
                unrecognized_reason: None,
                text: "Oi pessoal".to_string(),
                manually_reassigned: false,
                auto_resolved_after_calibration: false,
                embedding: Some(spk_a.clone()),
            },
            TranscriptSegment {
                id: 2,
                start_secs: 5.0,
                end_secs: 7.0,
                speaker_id: SpeakerId::Unrecognized,
                confidence: 0.59,
                unrecognized_reason: Some(UnrecognizedReason::LowSimilarity(0.59)),
                text: "Eu assumo o deploy.".to_string(),
                manually_reassigned: false,
                auto_resolved_after_calibration: false,
                embedding: Some(spk_a_shifted.clone()),
            },
            TranscriptSegment {
                id: 3,
                start_secs: 10.0,
                end_secs: 12.0,
                speaker_id: SpeakerId::Unrecognized,
                confidence: 0.59,
                unrecognized_reason: Some(UnrecognizedReason::LowSimilarity(0.59)),
                text: "Mando ainda hoje.".to_string(),
                manually_reassigned: false,
                auto_resolved_after_calibration: false,
                embedding: Some(spk_a_shifted.clone()),
            },
        ];

        segments[1].speaker_id = SpeakerId::Known(0);
        segments[1].manually_reassigned = true;
        segments[1].unrecognized_reason = None;
        tracker.calibrate_from_manual_assignment(2, SpeakerId::Known(0));
        assert_eq!(tracker.manual_sample_count(0), 1);

        let resolved = tracker.reclassify_unrecognized_segments(&mut segments);
        assert_eq!(resolved, 1);
        assert_eq!(segments[2].speaker_id, SpeakerId::Known(0));
        assert!(segments[2].auto_resolved_after_calibration);
        assert!(segments[2].unrecognized_reason.is_none());

        tracker.calibrate_from_manual_assignment(2, SpeakerId::Known(1));
        assert_eq!(tracker.manual_sample_count(0), 0);
        assert_eq!(tracker.manual_sample_count(1), 1);
    }

    #[test]
    fn monologue_60s_with_pauses_and_tone_variations_stays_single_speaker_until_distinct_speaker() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let mut session = crate::state::SessionState::new();

        // Speaker A baseline + two natural intonation/breathing pitch variations in the Grey Zone (0.50 & 0.56)
        let spk_a_base = unit_vec(16, 0, 0.0);
        let mut spk_a_tone_up = vec![0.0f32; 16];
        spk_a_tone_up[0] = 0.56;
        spk_a_tone_up[1] = (1.0f32 - 0.56 * 0.56).sqrt();
        l2_normalize(&mut spk_a_tone_up);

        let mut spk_a_soft = vec![0.0f32; 16];
        spk_a_soft[0] = 0.49;
        spk_a_soft[2] = (1.0f32 - 0.49 * 0.49).sqrt();
        l2_normalize(&mut spk_a_soft);

        // Simulate 60 seconds of a single speaker talking across 12 chunks with breathing pauses (0.5s..1.0s),
        // occasional grey-zone pitch variations, and one short < 1.8s filler ("É isso.").
        let chunks: Vec<(f64, f64, f32, &[f32], &str)> = vec![
            (0.0, 5.2, 4.8, &spk_a_base, "Bom dia a todos, vamos revisar o projeto."),
            (5.8, 10.5, 4.3, &spk_a_tone_up, "Primeiro ponto sobre arquitetura do serviço."),
            (11.3, 12.4, 0.9, &spk_a_soft, "É isso."), // < 1.8s micro-segment, 0.8s gap
            (13.0, 18.8, 5.4, &spk_a_base, "Precisamos estabilizar a detecção de voz."),
            (19.6, 25.0, 5.0, &spk_a_soft, "Mesmo com pausas rápidas para respirar."),
            (25.9, 32.1, 5.7, &spk_a_base, "E mudanças naturais de entonação na reunião."),
            (32.9, 39.2, 5.8, &spk_a_tone_up, "Não devemos criar participantes fantasmas."),
            (40.0, 46.5, 6.0, &spk_a_base, "Todos esses blocos pertencem à mesma pessoa."),
            (47.2, 53.0, 5.3, &spk_a_soft, "Falta só revisar os testes finais hoje."),
            (53.9, 60.0, 5.7, &spk_a_base, "Fechando os sessenta segundos de monólogo."),
        ];

        for (start, end, clean_dur, emb, text) in chunks {
            let res = tracker.assign_speaker_at(emb, start, end, clean_dur, 0.06, Some(0.90), false);
            assert_eq!(
                res.speaker_id,
                SpeakerId::Known(0),
                "Segment '{text}' ({start}..{end}s) created ghost speaker {:?}",
                res.speaker_id
            );
            session.push_segment_with_embedding(
                start,
                end,
                res.speaker_id,
                res.confidence,
                res.unrecognized_reason,
                text.to_string(),
                Some(emb.to_vec()),
            );
        }

        // Only 1 participant ("Participante A") across all 60 seconds, all consolidated!
        assert_eq!(tracker.speaker_count(), 1);
        assert_eq!(session.participants.len(), 1);
        assert_eq!(session.participants[0].display_name, "Participante A");
        assert_eq!(session.segments.len(), 1, "All <1.5s pauses merged into 1 clean block");
        assert_eq!(session.segments[0].start_secs, 0.0);
        assert_eq!(session.segments[0].end_secs, 60.0);

        // Now a completely distinct speaker (< 0.45 similarity) speaks cleanly for >= 1.8s (2.2s):
        let spk_b = unit_vec(16, 10, 0.0);
        // First a short < 1.8s micro-utterance from B with 1.5s gap -> must NOT create Participante B
        let short_b = tracker.assign_speaker_at(&spk_b, 61.5, 62.5, 0.9, 0.06, Some(0.90), false);
        assert_ne!(short_b.speaker_id, SpeakerId::Known(1));
        assert_eq!(tracker.speaker_count(), 1);

        // Then a >= 1.8s (2.2s) clean utterance from B -> enrolls Participante B!
        let valid_b = tracker.assign_speaker_at(&spk_b, 64.0, 66.2, 2.1, 0.06, Some(0.92), false);
        assert_eq!(valid_b.speaker_id, SpeakerId::Known(1));
        assert_eq!(tracker.speaker_count(), 2);
    }

    #[test]
    fn merging_speakers_absorbs_embeddings_with_3x_weight() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.45, 1.8, 0.08);
        let spk_a = unit_vec(16, 0, 0.0);
        let spk_c = unit_vec(16, 4, 0.0);

        assert_eq!(
            tracker
                .assign_speaker_at(&spk_a, 0.0, 2.5, 2.3, 0.05, Some(0.92), false)
                .speaker_id,
            SpeakerId::Known(0)
        );
        tracker.register_segment_embedding(1, SpeakerId::Known(0), &spk_a);

        assert_eq!(
            tracker
                .assign_speaker_at(&spk_c, 4.0, 6.5, 2.3, 0.05, Some(0.92), false)
                .speaker_id,
            SpeakerId::Known(1)
        );
        tracker.register_segment_embedding(2, SpeakerId::Known(1), &spk_c);

        tracker.merge_speakers(1, 0);
        assert_eq!(tracker.speaker_count(), 1);
        assert!(tracker.manual_sample_count(0) >= 1);
        let sim_to_a = tracker
            .similarity_to_speaker(0, &spk_c)
            .expect("target centroid exists");
        assert!(
            sim_to_a > 0.65,
            "Merged target centroid should strongly recognize absorbed speaker embeddings (got {sim_to_a})"
        );
    }

    #[test]
    fn condition_speech_trims_silence_and_normalizes_level() {
        // 0.5s silence + 1.0s quiet speech (0.015 amp) + 0.5s hangover silence @ 16 kHz
        let mut raw = vec![0.0f32; 8_000];
        for i in 0..16_000 {
            raw.push(0.015 * ((2.0 * PI * 220.0 * i as f32) / 16_000.0).sin() + 0.002);
        }
        raw.extend(vec![0.0f32; 8_000]);

        let active_len = SpeakerEmbedder::conditioned_active_len(&raw);
        assert!(
            active_len >= 15_500 && active_len <= 18_000,
            "Expected leading/trailing silence trimmed while keeping active 1s speech (got {active_len})"
        );

        let conditioned = SpeakerEmbedder::condition_speech_for_embedding(&raw);
        let rms_scaled = crate::audio::capture::compute_rms(&conditioned) / 32_768.0;
        assert!(
            (rms_scaled - 0.10).abs() < 0.03,
            "Expected normalized RMS near 0.10 (-20 dBFS), got {rms_scaled}"
        );
    }

    #[test]
    fn gallery_top3_scoring_caps_at_10_and_scores_mean_of_top3() {
        let mut tracker = SpeakerTracker::with_calibration(0.62, 0.50, 1.8, 0.08);
        let spk_base = unit_vec(16, 0, 0.0);
        assert_eq!(
            tracker
                .assign_speaker_at(&spk_base, 0.0, 2.2, 2.0, 0.06, Some(0.9), false)
                .speaker_id,
            SpeakerId::Known(0)
        );

        // Insert 14 pure match embeddings across variations to trigger 10-slot gallery eviction
        for step in 1..=14 {
            let mut v = vec![0.0f32; 16];
            v[0] = 0.85;
            v[(step % 4) + 1] = (1.0f32 - 0.85 * 0.85).sqrt();
            l2_normalize(&mut v);
            let t = step as f64 * 3.0;
            let res = tracker.assign_speaker_at(&v, t, t + 2.2, 2.0, 0.06, Some(0.9), false);
            assert_eq!(res.speaker_id, SpeakerId::Known(0));
        }

        assert!(
            tracker.centroids[0].auto_embeddings.len() <= GALLERY_MAX_SIZE,
            "Gallery size should stay capped at {GALLERY_MAX_SIZE}"
        );

        let score = tracker
            .similarity_to_speaker(0, &spk_base)
            .expect("speaker 0 should exist");
        assert!(
            score > 0.85,
            "Top-3 gallery similarity should score >= 0.85 for speaker variations, got {score}"
        );
    }
}
