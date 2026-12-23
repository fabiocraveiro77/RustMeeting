use anyhow::{Context, Result};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::audio::AudioNormalizer;

/// Decodes an audio file (`.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`) via `symphonia`,
/// converts it to `16000 Hz, Mono, PCM f32` via `rubato`, and streams chunks
/// to `on_chunk` along with normalized progress `[0.0..=1.0]`.
pub fn load_and_stream_audio_file<F>(
    path: &Path,
    cancel_flag: &AtomicBool,
    mut on_chunk: F,
) -> Result<()>
where
    F: FnMut(&[f32], f32) -> Result<()>,
{
    let file = File::open(path)
        .with_context(|| format!("Não foi possível abrir o arquivo: {}", path.display()))?;
    let total_bytes = file.metadata().map(|m| m.len()).unwrap_or(0).max(1);

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .with_context(|| format!("Formato de áudio não suportado: {}", path.display()))?;

    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("Nenhuma faixa de áudio encontrada no arquivo")?;

    let track_id = track.id;
    let total_frames_hint = track.codec_params.n_frames;
    let initial_sr = track.codec_params.sample_rate;
    let initial_ch = track.codec_params.channels.map(|c| c.count());

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Falha ao inicializar decodificador de áudio Symphonia")?;

    let mut normalizer: Option<AudioNormalizer> = match (initial_sr, initial_ch) {
        (Some(sr), Some(ch)) if sr > 0 && ch > 0 => Some(AudioNormalizer::new(sr, ch)?),
        _ => None,
    };

    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut decoded_frames: u64 = 0;

    loop {
        if cancel_flag.load(Ordering::Relaxed) {
            anyhow::bail!("Processamento de arquivo cancelado pelo usuário");
        }

        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => {
                return Err(err).context("Erro ao ler pacote de áudio");
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(err).context("Erro ao decodificar quadro de áudio"),
        };

        let spec = *decoded.spec();
        let frames = decoded.frames();
        decoded_frames += frames as u64;

        let norm = match normalizer.as_mut() {
            Some(n)
                if n.source_sample_rate() == spec.rate
                    && n.channels() == spec.channels.count() =>
            {
                n
            }
            _ => {
                let new_norm = AudioNormalizer::new(spec.rate, spec.channels.count())?;
                normalizer = Some(new_norm);
                normalizer.as_mut().expect("normalizer initialized")
            }
        };

        let sbuf = sample_buf.get_or_insert_with(|| {
            SampleBuffer::<f32>::new(decoded.capacity() as u64, spec)
        });
        if sbuf.capacity() < frames * spec.channels.count() {
            *sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }

        sbuf.copy_interleaved_ref(decoded);
        let mono_16k = norm.push_interleaved(sbuf.samples())?;

        let progress = if let Some(total) = total_frames_hint.filter(|&t| t > 0) {
            (decoded_frames as f32 / total as f32).clamp(0.0, 0.99)
        } else {
            let pos = format
                .tracks()
                .iter()
                .find(|t| t.id == track_id)
                .map(|_| decoded_frames as f32 / (total_bytes as f32 / 4.0).max(1.0))
                .unwrap_or(0.5);
            pos.clamp(0.0, 0.99)
        };

        if !mono_16k.is_empty() {
            on_chunk(&mono_16k, progress)?;
        }
    }

    if let Some(norm) = normalizer.as_mut() {
        let tail = norm.flush()?;
        if !tail.is_empty() {
            on_chunk(&tail, 1.0)?;
        } else {
            on_chunk(&[], 1.0)?;
        }
    }

    Ok(())
}

/// Convenience helper for loading an entire audio file into `16000 Hz, Mono, PCM f32`.
#[allow(dead_code)]
pub fn load_audio_file_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let cancel = AtomicBool::new(false);
    let mut all_samples = Vec::new();
    load_and_stream_audio_file(path, &cancel, |chunk, _| {
        all_samples.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok(all_samples)
}
