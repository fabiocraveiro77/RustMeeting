use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender};
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

use crate::audio::capture::{AudioSourceOption, CaptureSession};
use crate::audio::file_loader::load_and_stream_audio_file;
use crate::audio::TARGET_SAMPLE_RATE;
use crate::ml::diarizer::{SpeakerDiarizer, SpeakerTracker};
use crate::ml::transcriber::{split_words_at_boundary, WhisperTranscriber};
use crate::ml::vad::{SileroVad, SpeechSegment, SpeechSegmenter};
use crate::models::downloader::ModelDownloadState;
use crate::nlp::tasks::extract_action_items;
use crate::state::{AppPreferences, RecordingStatus, SessionState, WhisperModelChoice};

#[derive(Debug, Clone)]
pub enum PipelineCommand {
    StartLive {
        source: AudioSourceOption,
        include_mic: bool,
        mic_id: Option<String>,
    },
    SetPaused(bool),
    StopAndFinalize,
    ProcessFile(PathBuf),
    ExtractTasksNow,
    UpdatePreferences(AppPreferences),
}

struct LoadedModels {
    vad: SileroVad,
    diarizer: SpeakerDiarizer,
    transcriber: WhisperTranscriber,
    whisper_choice: WhisperModelChoice,
}

impl LoadedModels {
    fn load_from_dir(
        env: &ort::environment::Environment,
        models_dir: &Path,
        prefs: &AppPreferences,
        tracker: Arc<RwLock<SpeakerTracker>>,
    ) -> Result<Self> {
        let vad_path = models_dir.join("silero_vad.onnx");
        let emb_path = models_dir.join("speaker_embedding.onnx");
        let whisper_path = models_dir.join(prefs.whisper_model.filename());

        anyhow::ensure!(
            vad_path.exists(),
            "Modelo Silero VAD não encontrado em {}",
            vad_path.display()
        );
        anyhow::ensure!(
            emb_path.exists(),
            "Modelo de Speaker Embedding não encontrado em {}",
            emb_path.display()
        );
        anyhow::ensure!(
            whisper_path.exists(),
            "Modelo Whisper não encontrado em {}",
            whisper_path.display()
        );

        let vad = SileroVad::load(env, &vad_path)?;
        let diarizer = SpeakerDiarizer::load_with_shared_tracker(env, &emb_path, tracker)?;
        let transcriber = WhisperTranscriber::load(&whisper_path, &prefs.whisper_language)?;

        Ok(Self {
            vad,
            diarizer,
            transcriber,
            whisper_choice: prefs.whisper_model,
        })
    }
}

pub struct PipelineHandle {
    pub cmd_tx: Sender<PipelineCommand>,
    pub cancel_file_flag: Arc<AtomicBool>,
}

/// Spawns the dedicated ML & audio processing worker thread and returns a handle
/// used by the `egui` UI to send commands without blocking rendering.
pub fn spawn_pipeline_worker(
    runtime: tokio::runtime::Handle,
    session_state: Arc<RwLock<SessionState>>,
    prefs_state: Arc<RwLock<AppPreferences>>,
    download_state: Arc<RwLock<ModelDownloadState>>,
    tracker_state: Arc<RwLock<SpeakerTracker>>,
    repaint_ctx: egui::Context,
) -> PipelineHandle {
    let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded::<PipelineCommand>();
    let cancel_file_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_file_flag);

    std::thread::Builder::new()
        .name("vox-scribe-ml-worker".to_string())
        .spawn(move || {
            worker_loop(
                runtime,
                cmd_rx,
                session_state,
                prefs_state,
                download_state,
                tracker_state,
                cancel_clone,
                repaint_ctx,
            );
        })
        .expect("Falha ao iniciar thread de processamento ML");

    PipelineHandle {
        cmd_tx,
        cancel_file_flag,
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    runtime: tokio::runtime::Handle,
    cmd_rx: Receiver<PipelineCommand>,
    session_state: Arc<RwLock<SessionState>>,
    prefs_state: Arc<RwLock<AppPreferences>>,
    download_state: Arc<RwLock<ModelDownloadState>>,
    tracker_state: Arc<RwLock<SpeakerTracker>>,
    cancel_file_flag: Arc<AtomicBool>,
    repaint: egui::Context,
) {
    let mut ort_env: Option<ort::environment::Environment> = None;
    let mut loaded: Option<LoadedModels> = None;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            PipelineCommand::UpdatePreferences(new_prefs) => {
                *prefs_state.write() = new_prefs.clone();
                tracker_state.write().update_preferences(
                    new_prefs.match_threshold,
                    new_prefs.new_speaker_threshold,
                    new_prefs.min_speaker_duration,
                    new_prefs.overlap_margin,
                );
                if let Some(m) = loaded.as_mut() {
                    m.diarizer.update_thresholds(
                        new_prefs.match_threshold,
                        new_prefs.new_speaker_threshold,
                        new_prefs.min_speaker_duration,
                        new_prefs.overlap_margin,
                    );
                    m.transcriber.set_language(&new_prefs.whisper_language);
                    if m.whisper_choice != new_prefs.whisper_model {
                        let models_dir = download_state.read().models_dir.clone();
                        let new_path = models_dir.join(new_prefs.whisper_model.filename());
                        if new_path.exists() {
                            match WhisperTranscriber::load(&new_path, &new_prefs.whisper_language) {
                                Ok(t) => {
                                    m.transcriber = t;
                                    m.whisper_choice = new_prefs.whisper_model;
                                    info!("Modelo Whisper alternado para {:?}", new_prefs.whisper_model);
                                }
                                Err(err) => {
                                    warn!("Falha ao recarregar Whisper: {err:#}");
                                }
                            }
                        }
                    }
                }
            }

            PipelineCommand::StartLive {
                source,
                include_mic,
                mic_id,
            } => {
                let prefs = prefs_state.read().clone();
                if let Err(err) = ensure_models_loaded(
                    &mut ort_env,
                    &mut loaded,
                    &download_state,
                    &prefs,
                    Arc::clone(&tracker_state),
                ) {
                    set_error(&session_state, &repaint, format!("{err:#}"));
                    continue;
                }

                let models = loaded.as_mut().expect("loaded");
                models.vad.reset();
                models.diarizer.reset();
                models.diarizer.update_thresholds(
                    prefs.match_threshold,
                    prefs.new_speaker_threshold,
                    prefs.min_speaker_duration,
                    prefs.overlap_margin,
                );
                models.transcriber.reset_session();
                models.transcriber.set_language(&prefs.whisper_language);

                run_live_session(
                    &runtime,
                    &cmd_rx,
                    models,
                    &source,
                    include_mic,
                    mic_id.as_deref(),
                    &session_state,
                    &prefs_state,
                    &repaint,
                );
            }

            PipelineCommand::ProcessFile(path) => {
                let prefs = prefs_state.read().clone();
                if let Err(err) = ensure_models_loaded(
                    &mut ort_env,
                    &mut loaded,
                    &download_state,
                    &prefs,
                    Arc::clone(&tracker_state),
                ) {
                    set_error(&session_state, &repaint, format!("{err:#}"));
                    continue;
                }

                let models = loaded.as_mut().expect("loaded");
                models.vad.reset();
                models.diarizer.reset();
                models.diarizer.update_thresholds(
                    prefs.match_threshold,
                    prefs.new_speaker_threshold,
                    prefs.min_speaker_duration,
                    prefs.overlap_margin,
                );
                models.transcriber.reset_session();
                models.transcriber.set_language(&prefs.whisper_language);

                cancel_file_flag.store(false, Ordering::Relaxed);
                run_offline_file(
                    &runtime,
                    &path,
                    models,
                    &session_state,
                    &prefs_state,
                    &cancel_file_flag,
                    &repaint,
                );
            }

            PipelineCommand::ExtractTasksNow => {
                run_task_extraction(&runtime, &session_state, &prefs_state, &repaint);
            }

            PipelineCommand::SetPaused(_) | PipelineCommand::StopAndFinalize => {
                // Ignored when no live session is active
            }
        }
    }
}

fn ensure_models_loaded(
    ort_env: &mut Option<ort::environment::Environment>,
    loaded: &mut Option<LoadedModels>,
    download_state: &Arc<RwLock<ModelDownloadState>>,
    prefs: &AppPreferences,
    tracker: Arc<RwLock<SpeakerTracker>>,
) -> Result<()> {
    let models_dir = download_state.read().models_dir.clone();
    if let Some(m) = loaded.as_ref() {
        if m.whisper_choice == prefs.whisper_model {
            return Ok(());
        }
    }
    let env = match ort_env {
        Some(e) => e,
        None => {
            let e = ort::init()
                .with_name("vox-scribe")
                .build()
                .context("Falha ao inicializar ambiente ONNX Runtime")?;
            *ort_env = Some(e);
            ort_env.as_ref().expect("ort_env initialized")
        }
    };
    let m = LoadedModels::load_from_dir(env, &models_dir, prefs, tracker)
        .context("Modelos de IA ainda não estão prontos em ./models")?;
    *loaded = Some(m);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_live_session(
    runtime: &tokio::runtime::Handle,
    cmd_rx: &Receiver<PipelineCommand>,
    models: &mut LoadedModels,
    source: &AudioSourceOption,
    include_mic: bool,
    mic_id: Option<&str>,
    session_state: &Arc<RwLock<SessionState>>,
    prefs_state: &Arc<RwLock<AppPreferences>>,
    repaint: &egui::Context,
) {
    {
        let mut st = session_state.write();
        st.reset_for_new_session();
        st.status = RecordingStatus::Recording { elapsed_secs: 0.0 };
        st.status_banner = Some(format!("Capturando áudio: {}", source.label));
    }
    repaint.request_repaint();

    let (audio_tx, audio_rx) = crossbeam_channel::bounded::<Vec<f32>>(128);
    let state_for_rms = Arc::clone(session_state);
    let repaint_for_rms = repaint.clone();
    let rms_cb = Arc::new(move |rms: f32| {
        state_for_rms.write().live_input_level = rms;
        repaint_for_rms.request_repaint();
    });

    let capture = match CaptureSession::start(source, include_mic, mic_id, audio_tx, rms_cb) {
        Ok(c) => c,
        Err(err) => {
            set_error(session_state, repaint, format!("Erro ao iniciar captura: {err:#}"));
            return;
        }
    };

    let mut segmenter = SpeechSegmenter::new(prefs_state.read().vad_threshold);
    let mut is_paused = false;
    let mut timeline_change_points: Vec<f64> = Vec::new();

    loop {
        // Drain pending control commands without blocking
        let mut should_stop = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                PipelineCommand::SetPaused(p) => {
                    is_paused = p;
                    capture.set_paused(p);
                    let elapsed = segmenter.total_elapsed_secs();
                    let mut st = session_state.write();
                    st.status = if p {
                        RecordingStatus::Paused {
                            elapsed_secs: elapsed,
                        }
                    } else {
                        RecordingStatus::Recording {
                            elapsed_secs: elapsed,
                        }
                    };
                    if p {
                        st.live_input_level = 0.0;
                    }
                    repaint.request_repaint();
                }
                PipelineCommand::StopAndFinalize => {
                    should_stop = true;
                    break;
                }
                PipelineCommand::UpdatePreferences(new_prefs) => {
                    *prefs_state.write() = new_prefs.clone();
                    segmenter.set_threshold(new_prefs.vad_threshold);
                    models.diarizer.update_thresholds(
                        new_prefs.match_threshold,
                        new_prefs.new_speaker_threshold,
                        new_prefs.min_speaker_duration,
                        new_prefs.overlap_margin,
                    );
                    models.transcriber.set_language(&new_prefs.whisper_language);
                }
                _ => {}
            }
        }

        if should_stop {
            break;
        }

        match audio_rx.recv_timeout(std::time::Duration::from_millis(60)) {
            Ok(chunk) => {
                if is_paused {
                    continue;
                }
                let diarizer = &mut models.diarizer;
                let vad = &mut models.vad;
                let mut new_cuts = Vec::new();
                match segmenter.push_samples_with_scd(&chunk, vad, |start_sample, active| {
                    let cut = diarizer.evaluate_streaming_scd_at(start_sample, active)?;
                    if let Some(offset) = cut {
                        let cp_secs = (start_sample + offset as u64) as f64 / TARGET_SAMPLE_RATE as f64;
                        new_cuts.push(cp_secs);
                    }
                    Ok(cut)
                }) {
                    Ok(segs) => {
                        timeline_change_points.extend(new_cuts);
                        let elapsed = segmenter.total_elapsed_secs();
                        session_state.write().status = RecordingStatus::Recording {
                            elapsed_secs: elapsed,
                        };
                        for seg in segs {
                            process_speech_segment(
                                models,
                                &seg,
                                &mut timeline_change_points,
                                session_state,
                                repaint,
                                0,
                            );
                        }
                    }
                    Err(err) => {
                        error!("Erro no VAD/SCD durante captura ao vivo: {err:#}");
                    }
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                break;
            }
        }
    }

    drop(capture);

    // Flush any remaining in-progress speech
    if let Some(last_seg) = segmenter.flush() {
        models.diarizer.scd.reset();
        process_speech_segment(
            models,
            &last_seg,
            &mut timeline_change_points,
            session_state,
            repaint,
            0,
        );
    }

    session_state.write().live_input_level = 0.0;
    run_task_extraction(runtime, session_state, prefs_state, repaint);
}

fn run_offline_file(
    runtime: &tokio::runtime::Handle,
    path: &Path,
    models: &mut LoadedModels,
    session_state: &Arc<RwLock<SessionState>>,
    prefs_state: &Arc<RwLock<AppPreferences>>,
    cancel_flag: &Arc<AtomicBool>,
    repaint: &egui::Context,
) {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio")
        .to_string();

    {
        let mut st = session_state.write();
        st.reset_for_new_session();
        st.session_title = format!("Transcrição: {file_name}");
        st.status = RecordingStatus::ProcessingFile {
            progress: 0.0,
            file_name: file_name.clone(),
        };
        st.status_banner = Some(format!("Processando arquivo: {file_name}"));
    }
    repaint.request_repaint();

    let mut segmenter = SpeechSegmenter::new(prefs_state.read().vad_threshold);
    let mut timeline_change_points: Vec<f64> = Vec::new();

    let res = load_and_stream_audio_file(path, cancel_flag, |chunk_16k, progress| {
        {
            let mut st = session_state.write();
            st.status = RecordingStatus::ProcessingFile {
                progress,
                file_name: file_name.clone(),
            };
        }
        repaint.request_repaint();

        if !chunk_16k.is_empty() {
            let diarizer = &mut models.diarizer;
            let vad = &mut models.vad;
            let mut new_cuts = Vec::new();
            let segs = segmenter.push_samples_with_scd(chunk_16k, vad, |start_sample, active| {
                let cut = diarizer.evaluate_streaming_scd_at(start_sample, active)?;
                if let Some(offset) = cut {
                    let cp_secs = (start_sample + offset as u64) as f64 / TARGET_SAMPLE_RATE as f64;
                    new_cuts.push(cp_secs);
                }
                Ok(cut)
            })?;
            timeline_change_points.extend(new_cuts);
            for seg in segs {
                process_speech_segment(
                    models,
                    &seg,
                    &mut timeline_change_points,
                    session_state,
                    repaint,
                    0,
                );
            }
        }
        Ok(())
    });

    if let Err(err) = res {
        set_error(session_state, repaint, format!("Erro ao processar arquivo: {err:#}"));
        return;
    }

    if let Some(last_seg) = segmenter.flush() {
        models.diarizer.scd.reset();
        process_speech_segment(
            models,
            &last_seg,
            &mut timeline_change_points,
            session_state,
            repaint,
            0,
        );
    }

    run_task_extraction(runtime, session_state, prefs_state, repaint);
}

fn process_speech_segment(
    models: &mut LoadedModels,
    seg: &SpeechSegment,
    timeline_change_points: &mut Vec<f64>,
    session_state: &Arc<RwLock<SessionState>>,
    repaint: &egui::Context,
    depth: usize,
) {
    let seg_dur = seg.end_secs() - seg.start_secs();

    // Check for any residual speaker-change inflection point inside this segment
    // or a previously detected timeline change point that falls strictly inside it.
    let internal_split_rel = if depth < 4 && seg_dur >= 2.2 {
        let existing_cp = timeline_change_points
            .iter()
            .copied()
            .find(|&t| t > seg.start_secs() + 0.8 && t < seg.end_secs() - 0.8)
            .map(|t| t - seg.start_secs());

        if existing_cp.is_some() {
            existing_cp
        } else {
            match models.diarizer.find_internal_split_point(&seg.samples) {
                Ok(Some(offset)) => {
                    let rel = offset as f64 / TARGET_SAMPLE_RATE as f64;
                    timeline_change_points.push(seg.start_secs() + rel);
                    Some(rel)
                }
                Ok(None) => None,
                Err(err) => {
                    warn!("Erro na detecção interna de troca de falante: {err:#}");
                    None
                }
            }
        }
    } else {
        None
    };

    let trans_out = match models.transcriber.transcribe_with_words(&seg.samples) {
        Ok(Some(out)) => out,
        Ok(None) => return,
        Err(err) => {
            warn!("Erro ao transcrever segmento: {err:#}");
            return;
        }
    };

    // Align split precisely to Whisper word boundaries so no word is cut across a speaker change
    let active_cp_rel = internal_split_rel.or_else(|| {
        timeline_change_points
            .iter()
            .copied()
            .find(|&t| {
                trans_out.words.iter().any(|w| {
                    let abs_s = seg.start_secs() + w.start_secs;
                    let abs_e = seg.start_secs() + w.end_secs;
                    abs_s < t && abs_e > t
                })
            })
            .map(|t| t - seg.start_secs())
    });

    if depth < 4 {
        if let Some(split_rel) = active_cp_rel {
            if let Some((left_text, right_text, word_boundary_rel)) =
                split_words_at_boundary(&trans_out.words, split_rel, seg_dur)
            {
                let split_sample = ((word_boundary_rel * TARGET_SAMPLE_RATE as f64).round() as usize)
                    .clamp(1, seg.samples.len().saturating_sub(1));
                let split_abs_sample = seg.start_sample + split_sample as u64;
                let left_frac = split_sample as f32 / seg.samples.len().max(1) as f32;
                let left_active_secs = seg.active_speech_secs * left_frac;
                let right_active_secs = (seg.active_speech_secs - left_active_secs).max(0.0);

                let left_seg = SpeechSegment {
                    start_sample: seg.start_sample,
                    end_sample: split_abs_sample,
                    samples: seg.samples[..split_sample].to_vec(),
                    active_speech_secs: left_active_secs,
                };
                let right_seg = SpeechSegment {
                    start_sample: split_abs_sample,
                    end_sample: seg.end_sample,
                    samples: seg.samples[split_sample..].to_vec(),
                    active_speech_secs: right_active_secs,
                };

                push_diarized_segment(models, &left_seg, left_text, session_state, repaint);
                // Recursively handle any additional speaker switches in the remainder
                if right_seg.samples.len() >= (TARGET_SAMPLE_RATE as usize * 11) / 5 {
                    process_speech_segment(
                        models,
                        &right_seg,
                        timeline_change_points,
                        session_state,
                        repaint,
                        depth + 1,
                    );
                } else {
                    push_diarized_segment(models, &right_seg, right_text, session_state, repaint);
                }
                return;
            }
        }
    }

    push_diarized_segment(models, seg, trans_out.text, session_state, repaint);
}

fn push_diarized_segment(
    models: &mut LoadedModels,
    seg: &SpeechSegment,
    text: String,
    session_state: &Arc<RwLock<SessionState>>,
    repaint: &egui::Context,
) {
    let (diar_res, emb_opt) = match models.diarizer.identify_segment_with_embedding(
        &seg.samples,
        seg.start_secs(),
        seg.end_secs(),
        seg.active_speech_secs,
    ) {
        Ok(res) => res,
        Err(err) => {
            warn!("Erro na diarização: {err:#}");
            return;
        }
    };

    let seg_id = {
        let mut st = session_state.write();
        st.push_segment_with_embedding(
            seg.start_secs(),
            seg.end_secs(),
            diar_res.speaker_id,
            diar_res.confidence,
            diar_res.unrecognized_reason,
            text,
            emb_opt.clone(),
        )
    };

    if let Some(emb) = emb_opt {
        models
            .diarizer
            .tracker
            .write()
            .register_segment_embedding(seg_id, diar_res.speaker_id, &emb);
    }

    repaint.request_repaint();
}

fn run_task_extraction(
    runtime: &tokio::runtime::Handle,
    session_state: &Arc<RwLock<SessionState>>,
    prefs_state: &Arc<RwLock<AppPreferences>>,
    repaint: &egui::Context,
) {
    {
        let mut st = session_state.write();
        st.status = RecordingStatus::ExtractingTasks;
        st.last_task_extraction_error = None;
        st.status_banner = Some("Extraindo tarefas a seguir por participante...".to_string());
    }
    repaint.request_repaint();

    let snapshot = session_state.read().clone();
    let prefs = prefs_state.read().clone();

    let (items, banner, llm_error) = runtime.block_on(extract_action_items(&snapshot, &prefs));

    {
        let mut st = session_state.write();
        st.set_action_items(items);
        st.last_task_extraction_error = llm_error;
        st.status = RecordingStatus::Finished;
        st.status_banner = Some(banner);
    }
    repaint.request_repaint();
}

fn set_error(session_state: &Arc<RwLock<SessionState>>, repaint: &egui::Context, msg: String) {
    error!("{msg}");
    let mut st = session_state.write();
    st.status = RecordingStatus::Error(msg.clone());
    st.status_banner = Some(msg);
    repaint.request_repaint();
}
