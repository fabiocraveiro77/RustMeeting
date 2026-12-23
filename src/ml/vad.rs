use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Array3};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use std::collections::VecDeque;
use std::path::Path;

pub const SILERO_FRAME_SAMPLES: usize = 512;
pub const SCD_WINDOW_SAMPLES: usize = 28_800; // 1.8s @ 16 kHz for acoustic embedding stability
pub const SCD_HOP_SAMPLES: usize = 6_400;     // 0.4s @ 16 kHz step (2 steps = 0.8s hysteresis)
const SILERO_CONTEXT_SAMPLES: usize = 64;
const SAMPLE_RATE_16K: i64 = 16_000;

/// Streaming Silero VAD v5 ONNX wrapper operating on 512-sample (32ms) frames at 16 kHz.
pub struct SileroVad {
    session: Session,
    state: Array3<f32>,
    context: Array2<f32>,
}

impl SileroVad {
    pub fn load(env: &Environment, model_path: &Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Falha ao criar SessionBuilder (Silero VAD): {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Falha ao configurar otimização (Silero VAD): {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("Falha ao configurar threads (Silero VAD): {e}"))?
            .commit_from_file(model_path)
            .with_context(|| format!("Falha ao carregar Silero VAD em {}", model_path.display()))?;

        Ok(Self {
            session,
            state: Array3::zeros((2, 1, 128)),
            context: Array2::zeros((1, SILERO_CONTEXT_SAMPLES)),
        })
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Processes a single 512-sample 16 kHz mono frame and returns speech probability `[0.0, 1.0]`.
    pub fn process_frame(&mut self, frame_512: &[f32]) -> Result<f32> {
        anyhow::ensure!(
            frame_512.len() == SILERO_FRAME_SAMPLES,
            "Silero VAD v5 espera exatamente {} amostras (recebido {})",
            SILERO_FRAME_SAMPLES,
            frame_512.len()
        );

        let x = Array2::from_shape_vec((1, SILERO_FRAME_SAMPLES), frame_512.to_vec())?;
        let combined = ndarray::concatenate(ndarray::Axis(1), &[self.context.view(), x.view()])?;
        let sr = Array1::from_vec(vec![SAMPLE_RATE_16K]);

        let input_t = TensorRef::from_array_view(combined.view())?;
        let state_t = TensorRef::from_array_view(self.state.view())?;
        let sr_t = TensorRef::from_array_view(sr.view())?;

        let outputs = self.session.run(ort::inputs![
            "input" => input_t,
            "state" => state_t,
            "sr" => sr_t,
        ])?;

        let prob_arr = outputs["output"].try_extract_array::<f32>()?;
        let prob = prob_arr.iter().next().copied().unwrap_or(0.0).clamp(0.0, 1.0);

        let state_arr = outputs["stateN"].try_extract_array::<f32>()?;
        self.state = Array3::from_shape_vec((2, 1, 128), state_arr.iter().copied().collect())?;

        let total_cols = combined.ncols();
        self.context = combined
            .slice(ndarray::s![.., total_cols - SILERO_CONTEXT_SAMPLES..])
            .to_owned();

        Ok(prob)
    }
}

#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub start_sample: u64,
    pub end_sample: u64,
    pub samples: Vec<f32>,
    /// Clean active-speech duration detected by VAD (excluding pre-roll and silence hangover).
    pub active_speech_secs: f32,
}

impl SpeechSegment {
    pub fn start_secs(&self) -> f64 {
        self.start_sample as f64 / SAMPLE_RATE_16K as f64
    }

    pub fn end_secs(&self) -> f64 {
        self.end_sample as f64 / SAMPLE_RATE_16K as f64
    }
}

/// Stateful hysteresis segmenter on top of `SileroVad` (or energy fallback if needed).
/// Groups voiced frames into coherent utterances with pre-roll and hangover padding,
/// capping maximum segment length at ~12 seconds so live transcription stays responsive.
pub struct SpeechSegmenter {
    vad_threshold: f32,
    pre_roll_frames: usize,
    hangover_frames: usize,
    max_segment_frames: usize,
    min_segment_frames: usize,

    pending_samples: Vec<f32>,
    total_samples_seen: u64,
    pre_roll: VecDeque<(u64, Vec<f32>)>,
    in_speech: bool,
    silence_run: usize,
    active_start_sample: u64,
    active_samples: Vec<f32>,
    active_frames: usize,
    active_voiced_frames: usize,
    next_scd_eval_len: usize,
}

impl SpeechSegmenter {
    pub fn new(vad_threshold: f32) -> Self {
        Self {
            vad_threshold: vad_threshold.clamp(0.15, 0.95),
            pre_roll_frames: 8,       // ~256 ms
            hangover_frames: 15,      // ~480 ms
            max_segment_frames: 375,  // ~12.0 s
            min_segment_frames: 10,   // ~320 ms
            pending_samples: Vec::with_capacity(SILERO_FRAME_SAMPLES * 4),
            total_samples_seen: 0,
            pre_roll: VecDeque::with_capacity(12),
            in_speech: false,
            silence_run: 0,
            active_start_sample: 0,
            active_samples: Vec::new(),
            active_frames: 0,
            active_voiced_frames: 0,
            next_scd_eval_len: SCD_WINDOW_SAMPLES,
        }
    }

    pub fn set_threshold(&mut self, threshold: f32) {
        self.vad_threshold = threshold.clamp(0.15, 0.95);
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.pending_samples.clear();
        self.total_samples_seen = 0;
        self.pre_roll.clear();
        self.in_speech = false;
        self.silence_run = 0;
        self.active_start_sample = 0;
        self.active_samples.clear();
        self.active_frames = 0;
        self.active_voiced_frames = 0;
        self.next_scd_eval_len = SCD_WINDOW_SAMPLES;
    }

    pub fn total_elapsed_secs(&self) -> f64 {
        self.total_samples_seen as f64 / SAMPLE_RATE_16K as f64
    }

    /// Feeds arbitrary 16 kHz mono samples and returns any completed speech segments.
    #[allow(dead_code)]
    pub fn push_samples(
        &mut self,
        samples: &[f32],
        vad: &mut SileroVad,
    ) -> Result<Vec<SpeechSegment>> {
        self.push_samples_with_scd(samples, vad, |_, _| Ok(None))
    }

    /// Feeds arbitrary 16 kHz mono samples and drives stabilized sliding-window
    /// Speaker Change Detection (`1.8s` window / `0.4s` hop) during active speech.
    /// Whenever `scd_callback(active_start_sample, active_samples)` returns `Some(cut_offset)`,
    /// the active buffer is split immediately at `cut_offset` and the prefix is emitted.
    pub fn push_samples_with_scd<F>(
        &mut self,
        samples: &[f32],
        vad: &mut SileroVad,
        mut scd_callback: F,
    ) -> Result<Vec<SpeechSegment>>
    where
        F: FnMut(u64, &[f32]) -> Result<Option<usize>>,
    {
        self.pending_samples.extend_from_slice(samples);
        let mut completed = Vec::new();

        while self.pending_samples.len() >= SILERO_FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending_samples.drain(..SILERO_FRAME_SAMPLES).collect();
            let frame_start = self.total_samples_seen;
            self.total_samples_seen += SILERO_FRAME_SAMPLES as u64;

            let prob = vad.process_frame(&frame)?;
            let is_speech = prob >= self.vad_threshold;

            if !self.in_speech {
                if is_speech {
                    self.in_speech = true;
                    self.silence_run = 0;
                    self.active_samples.clear();
                    self.active_frames = 0;
                    self.active_voiced_frames = 1;
                    self.next_scd_eval_len = SCD_WINDOW_SAMPLES;

                    if let Some((first_start, _)) = self.pre_roll.front() {
                        self.active_start_sample = *first_start;
                        for (_, prev_frame) in self.pre_roll.drain(..) {
                            self.active_samples.extend_from_slice(&prev_frame);
                            self.active_frames += 1;
                        }
                    } else {
                        self.active_start_sample = frame_start;
                    }

                    self.active_samples.extend_from_slice(&frame);
                    self.active_frames += 1;
                } else {
                    if self.pre_roll.len() >= self.pre_roll_frames {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back((frame_start, frame));
                }
            } else {
                self.active_samples.extend_from_slice(&frame);
                self.active_frames += 1;

                if is_speech {
                    self.silence_run = 0;
                    self.active_voiced_frames += 1;
                } else {
                    self.silence_run += 1;
                }

                // Evaluate stabilized sliding-window Speaker Change Detection every 0.4s hop
                while self.active_samples.len() >= self.next_scd_eval_len {
                    if let Some(cut_offset) =
                        scd_callback(self.active_start_sample, &self.active_samples)?
                    {
                        if let Some(seg) = self.split_active_at(cut_offset) {
                            completed.push(seg);
                            continue;
                        }
                    }
                    self.next_scd_eval_len = self.active_samples.len().min(self.next_scd_eval_len)
                        + SCD_HOP_SAMPLES;
                }

                let end_reached = self.silence_run >= self.hangover_frames
                    || self.active_frames >= self.max_segment_frames;

                if end_reached {
                    if let Some(seg) = self.finalize_active_segment() {
                        completed.push(seg);
                    }
                }
            }
        }

        Ok(completed)
    }

    /// Splits the currently active speech buffer at `offset_samples`, returning the
    /// prefix segment `[0..offset_samples]` and keeping `[offset_samples..]` for the new speaker.
    pub fn split_active_at(&mut self, offset_samples: usize) -> Option<SpeechSegment> {
        if !self.in_speech || offset_samples == 0 || offset_samples >= self.active_samples.len() {
            return None;
        }
        let total_len = self.active_samples.len().max(1);
        let frac = offset_samples as f64 / total_len as f64;
        let prefix_voiced = ((self.active_voiced_frames as f64 * frac).round() as usize)
            .min(self.active_voiced_frames);
        let rem_voiced = self.active_voiced_frames.saturating_sub(prefix_voiced);

        let remainder = self.active_samples.split_off(offset_samples);
        let prefix = std::mem::replace(&mut self.active_samples, remainder);
        let prefix_start = self.active_start_sample;
        let prefix_end = prefix_start + offset_samples as u64;

        self.active_start_sample = prefix_end;
        self.active_frames = (self.active_samples.len() / SILERO_FRAME_SAMPLES).max(1);
        self.active_voiced_frames = rem_voiced;
        self.silence_run = 0;
        self.next_scd_eval_len = if self.active_samples.len() >= SCD_WINDOW_SAMPLES {
            self.active_samples.len() + SCD_HOP_SAMPLES
        } else {
            SCD_WINDOW_SAMPLES
        };

        let active_speech_secs =
            ((prefix_voiced * SILERO_FRAME_SAMPLES) as f32 / SAMPLE_RATE_16K as f32)
                .min(prefix.len() as f32 / SAMPLE_RATE_16K as f32);

        Some(SpeechSegment {
            start_sample: prefix_start,
            end_sample: prefix_end,
            samples: prefix,
            active_speech_secs,
        })
    }

    /// Flushes any in-progress speech segment at the end of a recording or file.
    pub fn flush(&mut self) -> Option<SpeechSegment> {
        if self.in_speech && self.active_frames >= self.min_segment_frames {
            return self.finalize_active_segment();
        }
        self.in_speech = false;
        self.active_samples.clear();
        self.active_frames = 0;
        self.active_voiced_frames = 0;
        self.silence_run = 0;
        self.next_scd_eval_len = SCD_WINDOW_SAMPLES;
        None
    }

    fn finalize_active_segment(&mut self) -> Option<SpeechSegment> {
        let seg = if self.active_frames >= self.min_segment_frames {
            let end_sample = self.active_start_sample + self.active_samples.len() as u64;
            let active_speech_secs = ((self.active_voiced_frames * SILERO_FRAME_SAMPLES) as f32
                / SAMPLE_RATE_16K as f32)
                .min(self.active_samples.len() as f32 / SAMPLE_RATE_16K as f32);
            Some(SpeechSegment {
                start_sample: self.active_start_sample,
                end_sample,
                samples: std::mem::take(&mut self.active_samples),
                active_speech_secs,
            })
        } else {
            self.active_samples.clear();
            None
        };

        self.in_speech = false;
        self.silence_run = 0;
        self.active_frames = 0;
        self.active_voiced_frames = 0;
        self.next_scd_eval_len = SCD_WINDOW_SAMPLES;
        self.pre_roll.clear();
        seg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_active_at_preserves_sample_alignment() {
        let mut seg = SpeechSegmenter::new(0.5);
        seg.in_speech = true;
        seg.active_start_sample = 16_000;
        seg.active_samples = (0..32_000).map(|i| i as f32).collect();
        seg.active_frames = 32_000 / SILERO_FRAME_SAMPLES;
        seg.active_voiced_frames = seg.active_frames;

        let prefix = seg
            .split_active_at(20_000)
            .expect("should split active buffer");
        assert_eq!(prefix.start_sample, 16_000);
        assert_eq!(prefix.end_sample, 36_000);
        assert_eq!(prefix.samples.len(), 20_000);
        assert_eq!(seg.active_start_sample, 36_000);
        assert_eq!(seg.active_samples.len(), 12_000);
        assert_eq!(seg.active_samples[0], 20_000.0);
    }
}
