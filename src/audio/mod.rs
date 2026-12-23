pub mod capture;
pub mod file_loader;

use anyhow::{Context, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

/// Internal standard audio format required across VAD, diarization, and Whisper.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const RESAMPLER_CHUNK_SIZE: usize = 1024;

/// Stateful audio normalizer that converts interleaved multi-channel PCM f32
/// at any source sample rate into `16000 Hz, Mono, PCM f32`.
pub struct AudioNormalizer {
    source_sample_rate: u32,
    channels: usize,
    pending_mono: Vec<f32>,
    resampler: Option<SincFixedIn<f32>>,
    output_buf: Vec<Vec<f32>>,
}

impl AudioNormalizer {
    pub fn new(source_sample_rate: u32, channels: usize) -> Result<Self> {
        anyhow::ensure!(source_sample_rate > 0, "Taxa de amostragem inválida: 0 Hz");
        anyhow::ensure!(channels > 0, "Número de canais inválido: 0");

        let (resampler, output_buf) = if source_sample_rate == TARGET_SAMPLE_RATE {
            (None, Vec::new())
        } else {
            let ratio = TARGET_SAMPLE_RATE as f64 / source_sample_rate as f64;
            let params = SincInterpolationParameters {
                sinc_len: 128,
                f_cutoff: 0.95,
                oversampling_factor: 128,
                interpolation: SincInterpolationType::Cubic,
                window: WindowFunction::BlackmanHarris2,
            };
            let resampler = SincFixedIn::<f32>::new(
                ratio,
                2.0,
                params,
                RESAMPLER_CHUNK_SIZE,
                1,
            )
            .context("Falha ao inicializar resampler rubato")?;
            let out_alloc = resampler.output_buffer_allocate(true);
            (Some(resampler), out_alloc)
        };

        Ok(Self {
            source_sample_rate,
            channels,
            pending_mono: Vec::with_capacity(RESAMPLER_CHUNK_SIZE * 2),
            resampler,
            output_buf,
        })
    }

    pub fn source_sample_rate(&self) -> u32 {
        self.source_sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Pushes interleaved PCM `f32` samples and returns any newly produced
    /// `16000 Hz, Mono, PCM f32` samples.
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> Result<Vec<f32>> {
        if interleaved.is_empty() {
            return Ok(Vec::new());
        }

        let mono = downmix_to_mono(interleaved, self.channels);
        self.push_mono(&mono)
    }

    /// Pushes planar (non-interleaved) channel slices and produces `16000 Hz, Mono, PCM f32`.
    pub fn push_planar(&mut self, channel_slices: &[&[f32]]) -> Result<Vec<f32>> {
        if channel_slices.is_empty() {
            return Ok(Vec::new());
        }
        let frames = channel_slices.iter().map(|c| c.len()).min().unwrap_or(0);
        if frames == 0 {
            return Ok(Vec::new());
        }
        let inv_ch = 1.0 / channel_slices.len() as f32;
        let mut mono = Vec::with_capacity(frames);
        for i in 0..frames {
            let mut sum = 0.0f32;
            for ch in channel_slices {
                sum += ch[i];
            }
            mono.push((sum * inv_ch).clamp(-1.0, 1.0));
        }
        self.push_mono(&mono)
    }

    pub fn push_mono(&mut self, mono: &[f32]) -> Result<Vec<f32>> {
        if mono.is_empty() {
            return Ok(Vec::new());
        }

        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(mono.to_vec());
        };

        self.pending_mono.extend_from_slice(mono);
        let mut out = Vec::with_capacity(
            (self.pending_mono.len() as f64 * TARGET_SAMPLE_RATE as f64
                / self.source_sample_rate as f64) as usize
                + 64,
        );

        while self.pending_mono.len() >= RESAMPLER_CHUNK_SIZE {
            let chunk: Vec<f32> = self.pending_mono.drain(..RESAMPLER_CHUNK_SIZE).collect();
            let input = [chunk.as_slice()];
            let (_, out_frames) = resampler
                .process_into_buffer(&input, &mut self.output_buf, None)
                .context("Erro durante resampling de bloco com rubato")?;
            out.extend_from_slice(&self.output_buf[0][..out_frames]);
        }

        Ok(out)
    }

    /// Flushes any buffered samples (useful at the end of a file or recording).
    pub fn flush(&mut self) -> Result<Vec<f32>> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(std::mem::take(&mut self.pending_mono));
        };

        if self.pending_mono.is_empty() {
            return Ok(Vec::new());
        }

        let remaining = std::mem::take(&mut self.pending_mono);
        let input = [remaining.as_slice()];
        let out_vecs = resampler
            .process_partial(Some(&input), None)
            .context("Erro ao finalizar resampling parcial")?;
        Ok(out_vecs.into_iter().next().unwrap_or_default())
    }
}

pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    let inv = 1.0 / channels as f32;
    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push((sum * inv).clamp(-1.0, 1.0));
    }
    mono
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_and_resample_48k_stereo_to_16k_mono() {
        let mut norm = AudioNormalizer::new(48_000, 2).expect("normalizer");
        // 1 second of 440 Hz stereo sine at 48 kHz
        let mut stereo = Vec::with_capacity(48_000 * 2);
        for i in 0..48_000 {
            let s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.5;
            stereo.push(s);
            stereo.push(s);
        }

        let mut out = norm.push_interleaved(&stereo).expect("push");
        out.extend(norm.flush().expect("flush"));

        // Expect roughly 16,000 samples (within sinc filter delay tolerance)
        assert!(
            (15_700..=16_200).contains(&out.len()),
            "unexpected output len: {}",
            out.len()
        );
        let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.3 && peak <= 1.0, "unexpected peak: {peak}");
    }
}
