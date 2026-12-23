use eframe::egui;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::audio::capture::{
    list_microphone_devices, list_system_audio_sources, AudioSourceOption, MicDeviceOption,
};
use crate::ml::diarizer::SpeakerTracker;
use crate::ml::pipeline::{spawn_pipeline_worker, PipelineCommand, PipelineHandle};
use crate::models::downloader::{
    ensure_models_downloaded, FileDownloadStatus, ModelDownloadState,
};
use crate::state::{
    format_mm_ss, AppPreferences, LlmProvider, Participant, RecordingStatus, SessionState,
    SpeakerId, TranscriptSegment, WhisperModelChoice, TURN_MERGE_MAX_GAP_SECS, UNRECOGNIZED_LABEL,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CenterTab {
    Transcript,
    ActionItems,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReassignAction {
    AssignKnown(u32),
    CreateNewParticipant,
    MarkUnrecognized,
}

fn render_reassignment_options(
    ui: &mut egui::Ui,
    current_speaker: SpeakerId,
    participants: &[Participant],
    close_menu_on_click: bool,
) -> Option<ReassignAction> {
    let mut action = None;
    for p in participants {
        let selected = current_speaker == SpeakerId::Known(p.id);
        if ui.selectable_label(selected, &p.display_name).clicked() {
            action = Some(ReassignAction::AssignKnown(p.id));
            if close_menu_on_click {
                ui.close_menu();
            }
        }
    }
    if !participants.is_empty() {
        ui.separator();
    }
    if ui.selectable_label(false, "+ Novo Participante").clicked() {
        action = Some(ReassignAction::CreateNewParticipant);
        if close_menu_on_click {
            ui.close_menu();
        }
    }
    if !current_speaker.is_unrecognized() {
        ui.separator();
        if ui
            .selectable_label(false, format!("⚠ {UNRECOGNIZED_LABEL}"))
            .clicked()
        {
            action = Some(ReassignAction::MarkUnrecognized);
            if close_menu_on_click {
                ui.close_menu();
            }
        }
    }
    action
}

pub struct VoxScribeApp {
    runtime: tokio::runtime::Handle,
    session_state: Arc<RwLock<SessionState>>,
    prefs_state: Arc<RwLock<AppPreferences>>,
    download_state: Arc<RwLock<ModelDownloadState>>,
    tracker_state: Arc<RwLock<SpeakerTracker>>,
    pipeline: Option<PipelineHandle>,
    config_path: PathBuf,

    system_sources: Vec<AudioSourceOption>,
    selected_source_idx: usize,
    mic_devices: Vec<MicDeviceOption>,
    selected_mic_idx: usize,
    include_mic: bool,

    participant_edit_bufs: HashMap<u32, String>,
    search_query: String,
    auto_scroll: bool,
    active_tab: CenterTab,
    show_tasks_drawer: bool,
    show_preferences: bool,
    draft_prefs: AppPreferences,
    last_seen_status_finished: bool,
    download_started_once: bool,
}

impl VoxScribeApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        runtime: tokio::runtime::Handle,
        models_dir: PathBuf,
    ) -> Self {
        configure_visuals(&cc.egui_ctx);

        let config_path = AppPreferences::default_config_path();
        let prefs = AppPreferences::load_from_path(&config_path);
        let session_state = Arc::new(RwLock::new(SessionState::new()));
        let prefs_state = Arc::new(RwLock::new(prefs.clone()));
        let download_state = Arc::new(RwLock::new(ModelDownloadState::new(
            models_dir,
            prefs.whisper_model,
        )));
        let tracker_state = Arc::new(RwLock::new(SpeakerTracker::with_calibration(
            prefs.match_threshold,
            prefs.new_speaker_threshold,
            prefs.min_speaker_duration,
            prefs.overlap_margin,
        )));

        let system_sources = list_system_audio_sources();
        let mic_devices = list_microphone_devices();

        let mut app = Self {
            runtime,
            session_state,
            prefs_state,
            download_state,
            tracker_state,
            pipeline: None,
            config_path,
            system_sources,
            selected_source_idx: 0,
            mic_devices,
            selected_mic_idx: 0,
            include_mic: false,
            participant_edit_bufs: HashMap::new(),
            search_query: String::new(),
            auto_scroll: true,
            active_tab: CenterTab::Transcript,
            show_tasks_drawer: false,
            show_preferences: false,
            draft_prefs: prefs,
            last_seen_status_finished: false,
            download_started_once: false,
        };

        app.ensure_pipeline_and_models(&cc.egui_ctx);
        app
    }

    fn ensure_pipeline_and_models(&mut self, ctx: &egui::Context) {
        if self.pipeline.is_none() {
            let handle = spawn_pipeline_worker(
                self.runtime.clone(),
                Arc::clone(&self.session_state),
                Arc::clone(&self.prefs_state),
                Arc::clone(&self.download_state),
                Arc::clone(&self.tracker_state),
                ctx.clone(),
            );
            self.pipeline = Some(handle);
        }

        if !self.download_started_once {
            self.download_started_once = true;
            self.trigger_model_download(ctx.clone());
        }
    }

    fn trigger_model_download(&self, ctx: egui::Context) {
        let models_dir = self.download_state.read().models_dir.clone();
        let whisper_choice = self.prefs_state.read().whisper_model;
        let dl_state = Arc::clone(&self.download_state);
        self.runtime.spawn(async move {
            let _ = ensure_models_downloaded(models_dir, whisper_choice, dl_state, Some(ctx)).await;
        });
    }

    fn send_cmd(&self, cmd: PipelineCommand) {
        if let Some(p) = &self.pipeline {
            let _ = p.cmd_tx.send(cmd);
        }
    }

    fn refresh_audio_devices(&mut self) {
        let prev_sys_id = self
            .system_sources
            .get(self.selected_source_idx)
            .map(|s| s.id.clone());
        self.system_sources = list_system_audio_sources();
        self.selected_source_idx = prev_sys_id
            .and_then(|id| self.system_sources.iter().position(|s| s.id == id))
            .unwrap_or(0);

        let prev_mic_id = self
            .mic_devices
            .get(self.selected_mic_idx)
            .map(|m| m.id.clone());
        self.mic_devices = list_microphone_devices();
        self.selected_mic_idx = prev_mic_id
            .and_then(|id| self.mic_devices.iter().position(|m| m.id == id))
            .unwrap_or(0);
    }

    fn render_top_bar(&mut self, ctx: &egui::Context) {
        let models_ready = self.download_state.read().all_required_ready;
        let status = self.session_state.read().status.clone();
        let live_rms = self.session_state.read().live_input_level;

        egui::TopBottomPanel::top("top_controls").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.heading("🎙 VoxScribe");
                ui.separator();

                let is_recording = matches!(status, RecordingStatus::Recording { .. });
                let is_paused = matches!(status, RecordingStatus::Paused { .. });
                let is_live = status.is_live_active();
                let is_busy = status.is_busy();

                // 1. Gravar Áudio do Sistema
                let rec_label = if is_recording {
                    "● Gravando..."
                } else {
                    "⏺ Gravar Áudio do Sistema"
                };
                let rec_btn = egui::Button::new(
                    egui::RichText::new(rec_label).strong().color(if is_recording {
                        egui::Color32::WHITE
                    } else {
                        egui::Color32::LIGHT_GREEN
                    }),
                )
                .fill(if is_recording {
                    egui::Color32::from_rgb(180, 40, 40)
                } else {
                    egui::Color32::from_rgb(35, 75, 45)
                });

                if ui
                    .add_enabled(models_ready && !is_busy, rec_btn)
                    .on_disabled_hover_text(if !models_ready {
                        "Aguarde o download dos modelos de IA"
                    } else {
                        "Sessão em andamento"
                    })
                    .clicked()
                {
                    if let Some(source) = self.system_sources.get(self.selected_source_idx).cloned()
                    {
                        let mic_id = self
                            .mic_devices
                            .get(self.selected_mic_idx)
                            .map(|m| m.id.clone());
                        self.participant_edit_bufs.clear();
                        self.show_tasks_drawer = false;
                        self.last_seen_status_finished = false;
                        self.send_cmd(PipelineCommand::StartLive {
                            source,
                            include_mic: self.include_mic,
                            mic_id,
                        });
                    }
                }

                // 2. Pausar / Retomar
                let pause_label = if is_paused { "▶ Retomar" } else { "⏸ Pausar" };
                if ui.add_enabled(is_live, egui::Button::new(pause_label)).clicked() {
                    self.send_cmd(PipelineCommand::SetPaused(!is_paused));
                }

                // 3. Finalizar Reunião
                if ui
                    .add_enabled(
                        is_live,
                        egui::Button::new(
                            egui::RichText::new("⏹ Finalizar Reunião")
                                .color(egui::Color32::from_rgb(255, 200, 120)),
                        ),
                    )
                    .clicked()
                {
                    self.send_cmd(PipelineCommand::StopAndFinalize);
                }

                // Cancel button if processing offline file
                if matches!(status, RecordingStatus::ProcessingFile { .. }) {
                    if ui.button("✖ Cancelar Arquivo").clicked() {
                        if let Some(p) = &self.pipeline {
                            p.cancel_file_flag.store(true, Ordering::Relaxed);
                        }
                    }
                }

                ui.separator();

                // 4. Importar Áudio (.mp3/.wav)
                if ui
                    .add_enabled(
                        models_ready && !is_busy,
                        egui::Button::new("📂 Importar Áudio (.mp3/.wav)"),
                    )
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Áudio", &["mp3", "wav", "flac", "ogg", "m4a"])
                        .pick_file()
                    {
                        self.participant_edit_bufs.clear();
                        self.show_tasks_drawer = false;
                        self.last_seen_status_finished = false;
                        self.send_cmd(PipelineCommand::ProcessFile(path));
                    }
                }

                ui.separator();

                // 5. Seletor de dispositivo de áudio + microfone
                let selected_label = self
                    .system_sources
                    .get(self.selected_source_idx)
                    .map(|s| s.label.clone())
                    .unwrap_or_else(|| "Selecionar dispositivo".to_string());

                ui.add_enabled_ui(!is_live, |ui| {
                    egui::ComboBox::from_id_salt("sys_audio_source")
                        .width(240.0)
                        .selected_text(&selected_label)
                        .show_ui(ui, |ui| {
                            for (idx, src) in self.system_sources.iter().enumerate() {
                                ui.selectable_value(&mut self.selected_source_idx, idx, &src.label);
                            }
                        });

                    if ui.button("🔄").on_hover_text("Atualizar dispositivos").clicked() {
                        self.refresh_audio_devices();
                    }

                    ui.checkbox(&mut self.include_mic, "Incluir meu Microfone");
                    if self.include_mic {
                        let mic_label = self
                            .mic_devices
                            .get(self.selected_mic_idx)
                            .map(|m| m.label.as_str())
                            .unwrap_or("Microfone");
                        egui::ComboBox::from_id_salt("mic_audio_source")
                            .width(160.0)
                            .selected_text(mic_label)
                            .show_ui(ui, |ui| {
                                for (idx, m) in self.mic_devices.iter().enumerate() {
                                    ui.selectable_value(&mut self.selected_mic_idx, idx, &m.label);
                                }
                            });
                    }
                });

                ui.separator();

                // 6. Exportação (.md / .json)
                let has_segments = !self.session_state.read().segments.is_empty();
                if ui
                    .add_enabled(has_segments, egui::Button::new("⬇ Exportar .md"))
                    .clicked()
                {
                    let md = self.session_state.read().export_markdown();
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name("reuniao-vox-scribe.md")
                        .add_filter("Markdown", &["md"])
                        .save_file()
                    {
                        if let Err(err) = std::fs::write(&path, md) {
                            self.session_state.write().status_banner =
                                Some(format!("Erro ao salvar Markdown: {err}"));
                        } else {
                            self.session_state.write().status_banner =
                                Some(format!("Exportado para {}", path.display()));
                        }
                    }
                }

                if ui
                    .add_enabled(has_segments, egui::Button::new("⬇ Exportar .json"))
                    .clicked()
                {
                    if let Ok(json) = self.session_state.read().export_json() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("reuniao-vox-scribe.json")
                            .add_filter("JSON", &["json"])
                            .save_file()
                        {
                            if let Err(err) = std::fs::write(&path, json) {
                                self.session_state.write().status_banner =
                                    Some(format!("Erro ao salvar JSON: {err}"));
                            } else {
                                self.session_state.write().status_banner =
                                    Some(format!("Exportado para {}", path.display()));
                            }
                        }
                    }
                }

                if ui.button("⚙ Preferências").clicked() {
                    self.draft_prefs = self.prefs_state.read().clone();
                    self.show_preferences = true;
                }
            });

            // Status / Live VU / Progress row
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                match &status {
                    RecordingStatus::Idle => {
                        ui.label(
                            egui::RichText::new("Pronto para gravar ou importar arquivo de áudio.")
                                .weak(),
                        );
                    }
                    RecordingStatus::Recording { elapsed_secs } => {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 100, 100),
                            format!("● GRAVANDO [{}]", format_mm_ss(*elapsed_secs)),
                        );
                        ui.add_space(8.0);
                        let normalized_level = (live_rms * 8.0).clamp(0.0, 1.0);
                        ui.add(
                            egui::ProgressBar::new(normalized_level)
                                .desired_width(140.0)
                                .text("Nível de Áudio"),
                        );
                    }
                    RecordingStatus::Paused { elapsed_secs } => {
                        ui.colored_label(
                            egui::Color32::YELLOW,
                            format!("⏸ PAUSADO [{}]", format_mm_ss(*elapsed_secs)),
                        );
                    }
                    RecordingStatus::ProcessingFile {
                        progress,
                        file_name,
                    } => {
                        ui.label(format!("Processando {file_name}:"));
                        ui.add(
                            egui::ProgressBar::new(*progress)
                                .desired_width(240.0)
                                .show_percentage(),
                        );
                    }
                    RecordingStatus::ExtractingTasks => {
                        ui.spinner();
                        ui.label("Consolidando transcrição e extraindo tarefas por participante...");
                    }
                    RecordingStatus::Finished => {
                        ui.colored_label(
                            egui::Color32::LIGHT_GREEN,
                            "✔ Reunião finalizada — transcrição e tarefas prontas.",
                        );
                    }
                    RecordingStatus::Error(err) => {
                        ui.colored_label(egui::Color32::from_rgb(255, 110, 110), format!("Erro: {err}"));
                    }
                }

                if let Some(banner) = &self.session_state.read().status_banner {
                    ui.separator();
                    ui.label(egui::RichText::new(banner).small().weak());
                }
            });

            self.render_model_download_banner(ui, ctx);
            ui.add_space(2.0);
        });
    }

    fn render_model_download_banner(&self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let dl = self.download_state.read().clone();
        if dl.all_required_ready && !dl.is_downloading {
            return;
        }

        ui.add_space(4.0);
        egui::Frame::none()
            .fill(egui::Color32::from_rgb(40, 44, 58))
            .rounding(6.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if dl.is_downloading {
                        ui.spinner();
                        ui.strong("Baixando modelos locais de IA para ./models ...");
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 190, 90),
                            "Modelos de IA pendentes em ./models",
                        );
                    }
                    ui.add(
                        egui::ProgressBar::new(dl.overall_progress())
                            .desired_width(220.0)
                            .show_percentage(),
                    );
                    if !dl.is_downloading && ui.button("Baixar / Tentar Novamente").clicked() {
                        self.trigger_model_download(ctx.clone());
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    for f in &dl.files {
                        let status_txt = match &f.status {
                            FileDownloadStatus::Ready => format!("✔ {}", f.filename),
                            FileDownloadStatus::Pending => format!("⏳ {}", f.filename),
                            FileDownloadStatus::Downloading { downloaded, total } => {
                                let mb_dl = *downloaded as f64 / (1024.0 * 1024.0);
                                if let Some(tot) = total {
                                    let mb_tot = *tot as f64 / (1024.0 * 1024.0);
                                    format!("⬇ {} ({:.1}/{:.1} MB)", f.filename, mb_dl, mb_tot)
                                } else {
                                    format!("⬇ {} ({:.1} MB)", f.filename, mb_dl)
                                }
                            }
                            FileDownloadStatus::Failed(e) => format!("✖ {} ({})", f.filename, e),
                        };
                        ui.label(egui::RichText::new(status_txt).small());
                        ui.separator();
                    }
                });
            });
    }

    fn render_participants_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("participants_panel")
            .default_width(270.0)
            .min_width(230.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.heading("Participantes");
                    let has_filter = self.session_state.read().selected_filter.is_some();
                    if has_filter {
                        if ui.small_button("Limpar filtro").clicked() {
                            self.session_state.write().selected_filter = None;
                        }
                    }
                });
                ui.label(
                    egui::RichText::new("Renomeie um participante para atualizar toda a transcrição e tarefas.")
                        .small()
                        .weak(),
                );
                ui.separator();

                let (participants, stats_map, unrec_stats, current_filter) = {
                    let st = self.session_state.read();
                    let mut map = HashMap::new();
                    for p in &st.participants {
                        map.insert(p.id, st.participant_stats(SpeakerId::Known(p.id)));
                    }
                    let unrec = st.participant_stats(SpeakerId::Unrecognized);
                    (st.participants.clone(), map, unrec, st.selected_filter)
                };

                egui::ScrollArea::vertical()
                    .id_salt("participants_scroll")
                    .show(ui, |ui| {
                        let mut pending_merge: Option<(u32, u32)> = None;

                        if participants.is_empty() && unrec_stats.0 == 0 {
                            ui.label(
                                egui::RichText::new("Nenhum falante detectado ainda.")
                                    .italics()
                                    .weak(),
                            );
                        }

                        for p in &participants {
                            let sid = SpeakerId::Known(p.id);
                            let (count, secs) = stats_map.get(&p.id).copied().unwrap_or((0, 0.0));
                            let is_filtered = current_filter == Some(sid);
                            let color = egui::Color32::from_rgb(p.color[0], p.color[1], p.color[2]);

                            let buf = self
                                .participant_edit_bufs
                                .entry(p.id)
                                .or_insert_with(|| p.display_name.clone());

                            egui::Frame::none()
                                .fill(if is_filtered {
                                    egui::Color32::from_rgb(48, 56, 72)
                                } else {
                                    egui::Color32::from_rgb(33, 36, 44)
                                })
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if is_filtered {
                                        color
                                    } else {
                                        egui::Color32::from_gray(55)
                                    },
                                ))
                                .rounding(6.0)
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (rect, _) = ui.allocate_exact_size(
                                            egui::vec2(10.0, 10.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().circle_filled(rect.center(), 5.0, color);

                                        let resp = ui.add(
                                            egui::TextEdit::singleline(buf)
                                                .desired_width(145.0)
                                                .hint_text(&p.default_label),
                                        );
                                        if resp.changed() {
                                            self.session_state
                                                .write()
                                                .rename_participant(p.id, buf.clone());
                                        }
                                    });

                                    let manual_samples =
                                        self.tracker_state.read().manual_sample_count(p.id);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{} falas • {}",
                                                count,
                                                format_mm_ss(secs)
                                            ))
                                            .small()
                                            .weak(),
                                        );
                                        if manual_samples > 0 {
                                            let cal_label = if manual_samples == 1 {
                                                "✓ Calibrado (1 amostra)".to_string()
                                            } else {
                                                format!("✓ Calibrado ({manual_samples} amostras)")
                                            };
                                            ui.label(
                                                egui::RichText::new(cal_label)
                                                    .small()
                                                    .color(egui::Color32::from_rgb(120, 225, 145)),
                                            );
                                        }
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let btn_lbl =
                                                    if is_filtered { "Mostrando" } else { "Filtrar" };
                                                if ui.small_button(btn_lbl).clicked() {
                                                    let mut st = self.session_state.write();
                                                    st.selected_filter = if is_filtered {
                                                        None
                                                    } else {
                                                        Some(sid)
                                                    };
                                                }
                                            },
                                        );
                                    });

                                    if participants.len() > 1 {
                                        ui.add_space(3.0);
                                        ui.horizontal(|ui| {
                                            egui::ComboBox::from_id_salt(format!(
                                                "merge_participant_{}",
                                                p.id
                                            ))
                                            .selected_text("Mesclar com...")
                                            .width(155.0)
                                            .show_ui(ui, |ui| {
                                                for target in &participants {
                                                    if target.id == p.id {
                                                        continue;
                                                    }
                                                    let tcolor = egui::Color32::from_rgb(
                                                        target.color[0],
                                                        target.color[1],
                                                        target.color[2],
                                                    );
                                                    let label = egui::RichText::new(format!(
                                                        "→ {}",
                                                        target.display_name
                                                    ))
                                                    .color(tcolor);
                                                    if ui.selectable_label(false, label).clicked() {
                                                        pending_merge = Some((p.id, target.id));
                                                        ui.close_menu();
                                                    }
                                                }
                                            });
                                        });
                                    }
                                });
                            ui.add_space(4.0);
                        }

                        if let Some((src_id, dst_id)) = pending_merge {
                            apply_manual_participant_merge(
                                &self.session_state,
                                &self.tracker_state,
                                src_id,
                                dst_id,
                            );
                            self.participant_edit_bufs.remove(&src_id);
                        }

                        // Dedicated "Não reconhecido" indicator section
                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        let is_unrec_filtered = current_filter == Some(SpeakerId::Unrecognized);
                        egui::Frame::none()
                            .fill(if is_unrec_filtered {
                                egui::Color32::from_rgb(80, 40, 40)
                            } else {
                                egui::Color32::from_rgb(56, 36, 36)
                            })
                            .stroke(egui::Stroke::new(
                                1.0,
                                egui::Color32::from_rgb(220, 120, 60),
                            ))
                            .rounding(6.0)
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(255, 195, 70),
                                        format!("⚠ {UNRECOGNIZED_LABEL}"),
                                    );
                                });
                                ui.label(
                                    egui::RichText::new(
                                        "Trechos com sobreposição ou baixa confiança (< limiar).",
                                    )
                                    .small()
                                    .weak(),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} trechos • {}",
                                            unrec_stats.0,
                                            format_mm_ss(unrec_stats.1)
                                        ))
                                        .small(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let lbl = if is_unrec_filtered {
                                                "Mostrando"
                                            } else {
                                                "Revisar"
                                            };
                                            if ui.small_button(lbl).clicked() {
                                                let mut st = self.session_state.write();
                                                st.selected_filter = if is_unrec_filtered {
                                                    None
                                                } else {
                                                    Some(SpeakerId::Unrecognized)
                                                };
                                                self.active_tab = CenterTab::Transcript;
                                            }
                                        },
                                    );
                                });
                            });
                    });
            });
    }

    fn render_tasks_bottom_drawer(&mut self, ctx: &egui::Context) {
        if !self.show_tasks_drawer {
            return;
        }
        egui::TopBottomPanel::bottom("tasks_bottom_panel")
            .resizable(true)
            .default_height(210.0)
            .min_height(120.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Tarefas a Seguir por Participante");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("✖ Ocultar painel").clicked() {
                            self.show_tasks_drawer = false;
                        }
                        if ui.small_button("🔄 Reprocessar Tarefas").clicked() {
                            self.send_cmd(PipelineCommand::ExtractTasksNow);
                        }
                    });
                });
                ui.separator();
                self.render_action_items_content(ui, "drawer_tasks_scroll");
            });
    }

    fn render_center_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.active_tab,
                    CenterTab::Transcript,
                    "📝 Transcrição",
                );
                let task_count = self.session_state.read().action_items.len();
                ui.selectable_value(
                    &mut self.active_tab,
                    CenterTab::ActionItems,
                    format!("✅ Tarefas a Seguir ({task_count})"),
                );

                ui.separator();
                if self.active_tab == CenterTab::Transcript {
                    ui.label("🔍");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.search_query)
                            .hint_text("Buscar na transcrição...")
                            .desired_width(190.0),
                    );
                    if !self.search_query.is_empty() && ui.small_button("✖").clicked() {
                        self.search_query.clear();
                    }
                    ui.checkbox(&mut self.auto_scroll, "Auto-rolagem");
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.toggle_value(&mut self.show_tasks_drawer, "Painel Inferior de Tarefas");
                });
            });
            ui.separator();

            match self.active_tab {
                CenterTab::Transcript => self.render_transcript_feed(ui),
                CenterTab::ActionItems => {
                    ui.horizontal(|ui| {
                        ui.heading("Tarefas a Seguir por Participante");
                        if ui.button("🔄 Reprocessar Tarefas").clicked() {
                            self.send_cmd(PipelineCommand::ExtractTasksNow);
                        }
                    });
                    ui.separator();
                    self.render_action_items_content(ui, "tab_tasks_scroll");
                }
            }
        });
    }

    fn render_transcript_feed(&mut self, ui: &mut egui::Ui) {
        render_transcript_feed_ui(
            ui,
            &self.session_state,
            &self.tracker_state,
            &self.search_query,
            self.auto_scroll,
        );
    }

    fn render_action_items_content(&self, ui: &mut egui::Ui, scroll_id: &str) {
        let (participants, items, extraction_error) = {
            let st = self.session_state.read();
            (
                st.participants.clone(),
                st.action_items.clone(),
                st.last_task_extraction_error.clone(),
            )
        };

        if let Some(err) = extraction_error {
            egui::Frame::none()
                .fill(egui::Color32::from_rgb(72, 34, 34))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(225, 110, 95)))
                .rounding(4.0)
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "⚠️ Erro na extração via LLM (fallback heurístico utilizado): {err}"
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(255, 200, 185)),
                    );
                });
            ui.add_space(4.0);
        }

        if items.is_empty() {
            ui.label(
                egui::RichText::new(
                    "Nenhuma tarefa extraída ainda. Clique em \"Finalizar Reunião\" ou \"Reprocessar Tarefas\" após transcrever.",
                )
                .weak(),
            );
            return;
        }

        let mut toggle_completion: Option<u64> = None;

        egui::ScrollArea::vertical()
            .id_salt(scroll_id)
            .show(ui, |ui| {
                let mut groups: Vec<(SpeakerId, String, [u8; 3])> = participants
                    .iter()
                    .map(|p| (SpeakerId::Known(p.id), p.display_name.clone(), p.color))
                    .collect();
                groups.push((
                    SpeakerId::Unrecognized,
                    UNRECOGNIZED_LABEL.to_string(),
                    [239, 83, 80],
                ));

                for (sid, name, rgb) in groups {
                    let group_items: Vec<_> =
                        items.iter().filter(|i| i.speaker_id == sid).collect();
                    if group_items.is_empty() {
                        continue;
                    }

                    let color = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(32, 35, 42))
                        .stroke(egui::Stroke::new(1.0, color.gamma_multiply(0.6)))
                        .rounding(6.0)
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new(name).strong().color(color));
                            ui.add_space(4.0);
                            for item in group_items {
                                ui.horizontal_wrapped(|ui| {
                                    let mut checked = item.completed;
                                    if ui.checkbox(&mut checked, "").changed() {
                                        toggle_completion = Some(item.id);
                                    }
                                    let text = if item.completed {
                                        egui::RichText::new(&item.task).strikethrough().weak()
                                    } else {
                                        egui::RichText::new(&item.task)
                                    };
                                    ui.label(text);

                                    if let Some(deadline) = &item.deadline {
                                        ui.label(
                                            egui::RichText::new(format!("[Prazo: {deadline}]"))
                                                .small()
                                                .color(egui::Color32::from_rgb(255, 200, 90)),
                                        );
                                    }
                                    if let Some(ts) = item.source_timestamp_secs {
                                        ui.label(
                                            egui::RichText::new(format!("[{}]", format_mm_ss(ts)))
                                                .monospace()
                                                .small()
                                                .weak(),
                                        );
                                    }
                                });
                                if let Some(quote) = &item.source_quote {
                                    ui.label(
                                        egui::RichText::new(format!("   ↳ \"{quote}\""))
                                            .small()
                                            .italics()
                                            .weak(),
                                    );
                                }
                            }
                        });
                    ui.add_space(6.0);
                }
            });

        if let Some(item_id) = toggle_completion {
            let mut st = self.session_state.write();
            if let Some(item) = st.action_items.iter_mut().find(|i| i.id == item_id) {
                item.completed = !item.completed;
            }
        }
    }

    fn render_preferences_window(&mut self, ctx: &egui::Context) {
        if !self.show_preferences {
            return;
        }

        let mut open = self.show_preferences;
        let mut should_save = false;
        let mut should_close = false;

        egui::Window::new("Preferências de Diarização, Whisper e LLM")
            .open(&mut open)
            .resizable(false)
            .default_width(500.0)
            .show(ctx, |ui| {
                ui.heading("Diarização e Calibração de Voz");

                ui.add(
                    egui::Slider::new(&mut self.draft_prefs.new_speaker_threshold, 0.30..=0.65)
                        .step_by(0.01)
                        .text("Sensibilidade de Novo Participante"),
                );
                ui.label(
                    egui::RichText::new(
                        "Menor = evita duplicar a mesma pessoa; Maior = separa vozes muito parecidas (padrão: 0.50)",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(4.0);

                ui.add(
                    egui::Slider::new(&mut self.draft_prefs.match_threshold, 0.50..=0.80)
                        .step_by(0.01)
                        .text("Confiança de Reconhecimento"),
                )
                .on_hover_text(
                    "Similaridade mínima para associar a um participante e atualizar seu centroide via EMA (padrão: 0.62)",
                );
                if self.draft_prefs.new_speaker_threshold > self.draft_prefs.match_threshold - 0.04 {
                    self.draft_prefs.new_speaker_threshold =
                        (self.draft_prefs.match_threshold - 0.04).max(0.30);
                }

                ui.add(
                    egui::Slider::new(&mut self.draft_prefs.min_speaker_duration, 1.0..=3.5)
                        .step_by(0.1)
                        .suffix("s")
                        .text("Tempo Mínimo para Novo Participante"),
                )
                .on_hover_text(
                    "Segmentos mais curtos que este limite nunca criam um novo participante (padrão: 1.8s)",
                );

                ui.add(
                    egui::Slider::new(&mut self.draft_prefs.overlap_margin, 0.02..=0.20)
                        .step_by(0.01)
                        .text("Margem mínima entre centroides"),
                );

                ui.add(
                    egui::Slider::new(&mut self.draft_prefs.vad_threshold, 0.25..=0.85)
                        .step_by(0.01)
                        .text("Sensibilidade VAD (Silero)"),
                );

                ui.add_space(4.0);
                if ui.button("Restaurar Padrões Calibrados").clicked() {
                    self.draft_prefs.restore_calibrated_defaults();
                }

                ui.separator();
                ui.heading("Transcrição e Idioma (Whisper / Tarefas)");
                ui.horizontal(|ui| {
                    ui.label("Idioma:");
                    egui::ComboBox::from_id_salt("pref_whisper_lang")
                        .selected_text(AppPreferences::language_display_label(
                            &self.draft_prefs.whisper_language,
                        ))
                        .width(230.0)
                        .show_ui(ui, |ui| {
                            for (code, label) in [
                                ("auto", "Auto (detecção >= 3.0s)"),
                                ("pt-BR", "Português (pt-BR)"),
                                ("en-US", "Inglês (en-US)"),
                            ] {
                                ui.selectable_value(
                                    &mut self.draft_prefs.whisper_language,
                                    code.to_string(),
                                    label,
                                );
                            }
                        });
                });

                ui.horizontal(|ui| {
                    ui.label("Modelo Whisper:");
                    egui::ComboBox::from_id_salt("pref_whisper_model")
                        .selected_text(self.draft_prefs.whisper_model.display_name())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.draft_prefs.whisper_model,
                                WhisperModelChoice::Base,
                                WhisperModelChoice::Base.display_name(),
                            );
                            ui.selectable_value(
                                &mut self.draft_prefs.whisper_model,
                                WhisperModelChoice::Small,
                                WhisperModelChoice::Small.display_name(),
                            );
                        });
                });

                ui.separator();
                ui.heading("Extração de Tarefas (LLM / Ollama / OpenAI)");
                ui.checkbox(
                    &mut self.draft_prefs.llm_enabled,
                    "Habilitar extração via API LLM (com fallback offline automático)",
                );

                ui.add_enabled_ui(self.draft_prefs.llm_enabled, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Provedor:");
                        ui.radio_value(
                            &mut self.draft_prefs.llm_provider,
                            LlmProvider::Ollama,
                            "Ollama Local",
                        );
                        ui.radio_value(
                            &mut self.draft_prefs.llm_provider,
                            LlmProvider::OpenAICompatible,
                            "OpenAI Compatible",
                        );
                    });

                    ui.horizontal(|ui| {
                        ui.label("Base URL:");
                        ui.text_edit_singleline(&mut self.draft_prefs.llm_base_url);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Modelo:");
                        ui.text_edit_singleline(&mut self.draft_prefs.llm_model);
                    });
                    ui.horizontal(|ui| {
                        ui.label("API Key:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.draft_prefs.llm_api_key)
                                .password(true),
                        );
                    });
                });

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Salvar Preferências").clicked() {
                        should_save = true;
                        should_close = true;
                    }
                    if ui.button("Cancelar").clicked() {
                        should_close = true;
                    }
                });
            });

        if should_save {
            self.draft_prefs.sanitize();
            let model_changed =
                self.prefs_state.read().whisper_model != self.draft_prefs.whisper_model;
            *self.prefs_state.write() = self.draft_prefs.clone();
            self.tracker_state.write().update_preferences(
                self.draft_prefs.match_threshold,
                self.draft_prefs.new_speaker_threshold,
                self.draft_prefs.min_speaker_duration,
                self.draft_prefs.overlap_margin,
            );
            match self.draft_prefs.save_to_path(&self.config_path) {
                Ok(()) => {
                    self.session_state.write().status_banner = Some(format!(
                        "Preferências salvas em {} e aplicadas em tempo real.",
                        self.config_path.display()
                    ));
                }
                Err(err) => {
                    self.session_state.write().status_banner =
                        Some(format!("Erro ao salvar preferências em disco: {err}"));
                }
            }
            self.send_cmd(PipelineCommand::UpdatePreferences(self.draft_prefs.clone()));
            if model_changed {
                self.download_state
                    .write()
                    .refresh_local_status(self.draft_prefs.whisper_model);
                if !self.download_state.read().all_required_ready {
                    self.trigger_model_download(ctx.clone());
                }
            }
        }

        if should_close || !open {
            self.show_preferences = false;
        }
    }
}

impl eframe::App for VoxScribeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let is_finished = matches!(
            self.session_state.read().status,
            RecordingStatus::Finished
        );
        if is_finished && !self.last_seen_status_finished {
            self.show_tasks_drawer = true;
            self.last_seen_status_finished = true;
        } else if !is_finished {
            self.last_seen_status_finished = false;
        }

        self.render_top_bar(ctx);
        self.render_participants_panel(ctx);
        self.render_tasks_bottom_drawer(ctx);
        self.render_center_panel(ctx);
        self.render_preferences_window(ctx);
    }
}

fn apply_manual_participant_merge(
    session_state: &Arc<RwLock<SessionState>>,
    tracker_state: &Arc<RwLock<SpeakerTracker>>,
    source_id: u32,
    target_id: u32,
) {
    if source_id == target_id {
        return;
    }
    let (src_name, dst_name) = {
        let st = session_state.read();
        (
            st.resolve_speaker_name(SpeakerId::Known(source_id)),
            st.resolve_speaker_name(SpeakerId::Known(target_id)),
        )
    };
    tracker_state.write().merge_speakers(source_id, target_id);
    let mut st = session_state.write();
    let moved = st.merge_participants(source_id, target_id);
    st.status_banner = Some(format!(
        "Participante '{src_name}' mesclado em '{dst_name}' ({moved} bloco(s) transferido(s), centroide reforçado 3.0x)."
    ));
}

fn apply_manual_speaker_calibration(
    session_state: &Arc<RwLock<SessionState>>,
    tracker_state: &Arc<RwLock<SpeakerTracker>>,
    seg_id: u64,
    new_speaker: SpeakerId,
) {
    let mut segments_snapshot = {
        let mut st = session_state.write();
        st.reassign_segment(seg_id, new_speaker);
        st.segments.clone()
    };

    let auto_resolved = {
        let mut tracker = tracker_state.write();
        tracker.calibrate_from_manual_assignment(seg_id, new_speaker);
        tracker.reclassify_unrecognized_segments(&mut segments_snapshot)
    };

    let mut st = session_state.write();
    if auto_resolved > 0 {
        for updated in &segments_snapshot {
            if updated.auto_resolved_after_calibration {
                if let Some(target) = st.segments.iter_mut().find(|s| s.id == updated.id) {
                    if target.speaker_id.is_unrecognized() {
                        target.speaker_id = updated.speaker_id;
                        target.confidence = updated.confidence;
                        target.unrecognized_reason = None;
                        target.auto_resolved_after_calibration = true;
                    }
                }
            }
        }
        st.status_banner = Some(format!(
            "Calibração aplicada: {auto_resolved} fala(s) \"Não reconhecido\" reclassificada(s) automaticamente."
        ));
    }
    st.merge_adjacent_same_speaker_turns(TURN_MERGE_MAX_GAP_SECS);
}

fn has_unmerged_adjacent_turns(segments: &[TranscriptSegment], max_gap_secs: f64) -> bool {
    segments.windows(2).any(|w| {
        matches!(w[0].speaker_id, SpeakerId::Known(_))
            && w[0].speaker_id == w[1].speaker_id
            && (w[1].start_secs - w[0].end_secs) < max_gap_secs
    })
}

fn render_transcript_feed_ui(
    ui: &mut egui::Ui,
    session_state: &Arc<RwLock<SessionState>>,
    tracker_state: &Arc<RwLock<SpeakerTracker>>,
    search_query: &str,
    auto_scroll: bool,
) -> Option<(egui::Id, egui::Rect)> {
    let needs_merge = {
        let st = session_state.read();
        has_unmerged_adjacent_turns(&st.segments, TURN_MERGE_MAX_GAP_SECS)
    };
    if needs_merge {
        session_state
            .write()
            .merge_adjacent_same_speaker_turns(TURN_MERGE_MAX_GAP_SECS);
    }
    let (segments, participants, filter) = {
        let st = session_state.read();
        (
            st.segments.clone(),
            st.participants.clone(),
            st.selected_filter,
        )
    };

    let query = search_query.trim().to_lowercase();
    let filtered: Vec<_> = segments
        .iter()
        .filter(|seg| {
            if let Some(f) = filter {
                if seg.speaker_id != f {
                    return false;
                }
            }
            if !query.is_empty() && !seg.text.to_lowercase().contains(&query) {
                return false;
            }
            true
        })
        .collect();

    if filtered.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label(
                egui::RichText::new(
                    "Nenhuma fala transcrita para os filtros atuais. Clique em \"Gravar Áudio do Sistema\" ou \"Importar Áudio\".",
                )
                .weak(),
            );
        });
        return None;
    }

    let mut pending_reassignment: Option<(u64, SpeakerId)> = None;
    let mut pending_new_participant_for_seg: Option<u64> = None;
    let mut first_combo: Option<(egui::Id, egui::Rect)> = None;

    egui::ScrollArea::vertical()
        .id_salt("transcript_feed_scroll")
        .stick_to_bottom(auto_scroll)
        .show(ui, |ui| {
            for seg in filtered {
                let (speaker_name, rgb) = {
                    let st = session_state.read();
                    (
                        st.resolve_speaker_name(seg.speaker_id),
                        st.resolve_speaker_color(seg.speaker_id),
                    )
                };
                let badge_color = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                let is_unrec = seg.speaker_id.is_unrecognized();

                let row_frame = egui::Frame::none()
                    .fill(if is_unrec {
                        egui::Color32::from_rgb(55, 34, 32)
                    } else {
                        egui::Color32::from_rgb(30, 33, 40)
                    })
                    .stroke(egui::Stroke::new(
                        1.0,
                        if is_unrec {
                            egui::Color32::from_rgb(225, 135, 55)
                        } else {
                            egui::Color32::from_gray(48)
                        },
                    ))
                    .rounding(6.0)
                    .inner_margin(8.0);

                let mut handle_action = |action: Option<ReassignAction>| {
                    if let Some(act) = action {
                        match act {
                            ReassignAction::AssignKnown(pid) => {
                                pending_reassignment = Some((seg.id, SpeakerId::Known(pid)));
                            }
                            ReassignAction::CreateNewParticipant => {
                                pending_new_participant_for_seg = Some(seg.id);
                            }
                            ReassignAction::MarkUnrecognized => {
                                pending_reassignment = Some((seg.id, SpeakerId::Unrecognized));
                            }
                        }
                    }
                };

                row_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("[{}]", seg.formatted_time_range()))
                                .monospace()
                                .weak(),
                        );

                        let badge_frame = egui::Frame::none()
                            .fill(if is_unrec {
                                egui::Color32::from_rgb(190, 55, 50)
                            } else {
                                badge_color.gamma_multiply(0.28)
                            })
                            .stroke(egui::Stroke::new(1.0, badge_color))
                            .rounding(4.0)
                            .inner_margin(egui::Margin::symmetric(6.0, 2.0));

                        let badge_resp = badge_frame.show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&speaker_name)
                                        .strong()
                                        .color(if is_unrec {
                                            egui::Color32::from_rgb(255, 235, 140)
                                        } else {
                                            badge_color
                                        }),
                                )
                                .selectable(false),
                            );
                        });
                        badge_resp.response.context_menu(|ui| {
                            ui.label("Reatribuir falante:");
                            ui.separator();
                            handle_action(render_reassignment_options(
                                ui,
                                seg.speaker_id,
                                &participants,
                                true,
                            ));
                        });

                        let combo_label = if is_unrec {
                            "Atribuir a..."
                        } else {
                            "Reatribuir..."
                        };
                        let combo_resp =
                            egui::ComboBox::from_id_salt(format!("reassign_combo_{}", seg.id))
                                .selected_text(combo_label)
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    handle_action(render_reassignment_options(
                                        ui,
                                        seg.speaker_id,
                                        &participants,
                                        false,
                                    ));
                                });
                        if first_combo.is_none() {
                            first_combo = Some((combo_resp.response.id, combo_resp.response.rect));
                        }

                        if let Some(reason) = seg.unrecognized_reason {
                            let reason_text = format!("({})", reason.short_label());
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&reason_text)
                                        .small()
                                        .color(egui::Color32::from_rgb(255, 195, 95)),
                                )
                                .truncate(),
                            )
                            .on_hover_text(reason_text);
                        }

                        if seg.auto_resolved_after_calibration {
                            ui.label(
                                egui::RichText::new("✨ Auto-calibrado")
                                    .small()
                                    .color(egui::Color32::from_rgb(130, 220, 240)),
                            )
                            .on_hover_text(
                                "Reclassificado automaticamente após calibração manual do perfil vocal.",
                            );
                        }
                    });

                    ui.add_space(3.0);
                    let text_resp = ui.label(&seg.text);
                    text_resp.context_menu(|ui| {
                        ui.label("Reatribuir falante:");
                        ui.separator();
                        handle_action(render_reassignment_options(
                            ui,
                            seg.speaker_id,
                            &participants,
                            true,
                        ));
                    });
                });

                ui.add_space(4.0);
            }
        });

    if let Some((seg_id, new_speaker)) = pending_reassignment {
        apply_manual_speaker_calibration(session_state, tracker_state, seg_id, new_speaker);
    }
    if let Some(seg_id) = pending_new_participant_for_seg {
        let new_id = {
            let mut st = session_state.write();
            st.create_manual_participant(None)
        };
        apply_manual_speaker_calibration(
            session_state,
            tracker_state,
            seg_id,
            SpeakerId::Known(new_id),
        );
    }

    first_combo
}

fn configure_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_rounding = egui::Rounding::same(8.0);
    ctx.set_visuals(visuals);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::UnrecognizedReason;

    #[test]
    fn transcript_reassignment_combobox_opens_and_reassigns_segment() {
        let state = Arc::new(RwLock::new(SessionState::new()));
        let tracker = Arc::new(RwLock::new(SpeakerTracker::with_calibration(
            0.62, 0.45, 1.8, 0.08,
        )));
        let maria_voice = vec![1.0, 0.0, 0.0, 0.0];
        let other_voice = vec![0.0, 1.0, 0.0, 0.0];
        {
            let mut st = state.write();
            let mut tr = tracker.write();
            st.ensure_participant(0);
            st.rename_participant(0, "Maria".to_string());
            st.ensure_participant(1);

            let s1 = st.push_segment_with_embedding(
                1.0,
                4.0,
                SpeakerId::Unrecognized,
                0.42,
                Some(UnrecognizedReason::LowSimilarity(0.42)),
                "Vou revisar o contrato amanhã.".to_string(),
                Some(maria_voice.clone()),
            );
            tr.register_segment_embedding(s1, SpeakerId::Unrecognized, &maria_voice);

            let s2 = st.push_segment_with_embedding(
                5.0,
                8.0,
                SpeakerId::Known(1),
                0.90,
                None,
                "Perfeito, obrigada!".to_string(),
                Some(other_voice.clone()),
            );
            tr.register_segment_embedding(s2, SpeakerId::Known(1), &other_voice);

            let s3 = st.push_segment_with_embedding(
                9.0,
                12.0,
                SpeakerId::Unrecognized,
                0.45,
                Some(UnrecognizedReason::LowSimilarity(0.45)),
                "Envio ainda hoje.".to_string(),
                Some(maria_voice.clone()),
            );
            tr.register_segment_embedding(s3, SpeakerId::Unrecognized, &maria_voice);
        }

        let ctx = egui::Context::default();
        let mut first_combo = None;

        // Pass 1: lay out the feed and capture the first segment's ComboBox id & rect.
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                first_combo = render_transcript_feed_ui(ui, &state, &tracker, "", false);
            });
        });

        let (combo_id, rect) = first_combo.expect("ComboBox should be rendered");
        let click_pos = rect.center();

        // Pass 2: press and release primary mouse button on the ComboBox.
        let mut input = egui::RawInput::default();
        input.events.push(egui::Event::PointerMoved(click_pos));
        input.events.push(egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        input.events.push(egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });

        let mut popup_opened = false;
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                render_transcript_feed_ui(ui, &state, &tracker, "", false);
                popup_opened = egui::ComboBox::is_open(ctx, combo_id);
            });
        });

        assert!(
            popup_opened,
            "Clicking the transcript ComboBox must open the participants dropdown"
        );

        // Pass 3: render the open popup so its widgets are registered in egui's hit-test tree.
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                render_transcript_feed_ui(ui, &state, &tracker, "", false);
            });
        });

        let mut maria_pos = None;
        for clipped in &out.shapes {
            if let egui::epaint::Shape::Text(text_shape) = &clipped.shape {
                if text_shape.galley.text() == "Maria" {
                    maria_pos = Some(text_shape.pos + egui::vec2(10.0, 6.0));
                }
            }
        }
        let target_pos = maria_pos.expect("Dropdown should render participant name 'Maria'");

        // Pass 4: click "Maria" in the open popup to reassign segment 1 & calibrate.
        let mut select_input = egui::RawInput::default();
        select_input.events.push(egui::Event::PointerMoved(target_pos));
        select_input.events.push(egui::Event::PointerButton {
            pos: target_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        select_input.events.push(egui::Event::PointerButton {
            pos: target_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });

        let _ = ctx.run(select_input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                render_transcript_feed_ui(ui, &state, &tracker, "", false);
            });
        });

        let st = state.read();
        assert_eq!(
            st.segments[0].speaker_id,
            SpeakerId::Known(0),
            "Selecting 'Maria' from the dropdown should reassign the segment to Maria"
        );
        assert_eq!(
            tracker.read().manual_sample_count(0),
            1,
            "Manual assignment must register a calibrated sample for Maria"
        );
        assert_eq!(
            st.segments[2].speaker_id,
            SpeakerId::Known(0),
            "Retroactive calibration should resolve matching unrecognized segment to Maria"
        );
        assert!(
            st.segments[2].auto_resolved_after_calibration,
            "Auto-resolved segment must carry the UI feedback flag"
        );
    }

    #[test]
    fn participant_merge_moves_blocks_absorbs_embeddings_and_merges_turns() {
        let state = Arc::new(RwLock::new(SessionState::new()));
        let tracker = Arc::new(RwLock::new(SpeakerTracker::with_calibration(
            0.62, 0.45, 1.8, 0.08,
        )));
        let emb_a = vec![1.0, 0.0, 0.0, 0.0];
        let emb_c = vec![0.0, 1.0, 0.0, 0.0];

        {
            let mut st = state.write();
            let mut tr = tracker.write();
            st.ensure_participant(0);
            st.ensure_participant(1);
            tr.assign_speaker_at(&emb_a, 0.0, 3.0, 2.8, 0.05, Some(0.92), false);
            let s1 = st.push_segment_with_embedding(
                0.0,
                3.0,
                SpeakerId::Known(0),
                0.95,
                None,
                "Início da fala.".to_string(),
                Some(emb_a.clone()),
            );
            tr.register_segment_embedding(s1, SpeakerId::Known(0), &emb_a);

            tr.assign_speaker_at(&emb_c, 3.5, 6.0, 2.3, 0.05, Some(0.92), false);
            let s2 = st.push_segment_with_embedding(
                3.5,
                6.0,
                SpeakerId::Known(1),
                0.90,
                None,
                "Continuação da mesma pessoa.".to_string(),
                Some(emb_c.clone()),
            );
            tr.register_segment_embedding(s2, SpeakerId::Known(1), &emb_c);
        }

        apply_manual_participant_merge(&state, &tracker, 1, 0);

        let st = state.read();
        assert_eq!(st.participants.len(), 1);
        assert_eq!(st.participants[0].id, 0);
        assert_eq!(st.segments.len(), 1);
        assert_eq!(
            st.segments[0].text,
            "Início da fala. Continuação da mesma pessoa."
        );
        assert_eq!(st.segments[0].end_secs, 6.0);
        assert!(tracker.read().manual_sample_count(0) >= 1);
    }
}
