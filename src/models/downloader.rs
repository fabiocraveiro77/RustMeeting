use anyhow::{Context, Result};
use futures_util::StreamExt;
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tracing::{error, info, warn};

use crate::state::WhisperModelChoice;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    SileroVad,
    SpeakerEmbedding,
    WhisperBase,
    WhisperSmall,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub kind: ModelKind,
    pub filename: &'static str,
    pub label: &'static str,
    pub url: &'static str,
    pub min_expected_bytes: u64,
}

pub const SILERO_VAD_SPEC: ModelSpec = ModelSpec {
    kind: ModelKind::SileroVad,
    filename: "silero_vad.onnx",
    label: "Silero VAD v5 (ONNX)",
    url: "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
    min_expected_bytes: 500_000,
};

pub const SPEAKER_EMBEDDING_SPEC: ModelSpec = ModelSpec {
    kind: ModelKind::SpeakerEmbedding,
    filename: "speaker_embedding.onnx",
    label: "WeSpeaker ResNet34-LM (ONNX)",
    url: "https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/main/onnx/model.onnx",
    min_expected_bytes: 5_000_000,
};

pub const WHISPER_BASE_SPEC: ModelSpec = ModelSpec {
    kind: ModelKind::WhisperBase,
    filename: "ggml-base.bin",
    label: "Whisper Base (ggml-base.bin)",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    min_expected_bytes: 50_000_000,
};

pub const WHISPER_SMALL_SPEC: ModelSpec = ModelSpec {
    kind: ModelKind::WhisperSmall,
    filename: "ggml-small.bin",
    label: "Whisper Small (ggml-small.bin)",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    min_expected_bytes: 150_000_000,
};

#[derive(Debug, Clone, PartialEq)]
pub enum FileDownloadStatus {
    Pending,
    Downloading { downloaded: u64, total: Option<u64> },
    Ready,
    Failed(String),
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ModelFileProgress {
    pub kind: ModelKind,
    pub label: String,
    pub filename: String,
    pub status: FileDownloadStatus,
}

#[derive(Debug, Clone)]
pub struct ModelDownloadState {
    pub models_dir: PathBuf,
    pub files: Vec<ModelFileProgress>,
    pub is_downloading: bool,
    pub all_required_ready: bool,
    pub last_error: Option<String>,
}

impl ModelDownloadState {
    pub fn new(models_dir: PathBuf, whisper_choice: WhisperModelChoice) -> Self {
        let specs = required_specs(whisper_choice);
        let files = specs
            .iter()
            .map(|spec| {
                let exists = is_model_valid(&models_dir.join(spec.filename), spec.min_expected_bytes);
                ModelFileProgress {
                    kind: spec.kind,
                    label: spec.label.to_string(),
                    filename: spec.filename.to_string(),
                    status: if exists {
                        FileDownloadStatus::Ready
                    } else {
                        FileDownloadStatus::Pending
                    },
                }
            })
            .collect::<Vec<_>>();
        let all_required_ready = files
            .iter()
            .all(|f| matches!(f.status, FileDownloadStatus::Ready));

        Self {
            models_dir,
            files,
            is_downloading: false,
            all_required_ready,
            last_error: None,
        }
    }

    pub fn refresh_local_status(&mut self, whisper_choice: WhisperModelChoice) {
        let specs = required_specs(whisper_choice);
        self.files = specs
            .iter()
            .map(|spec| {
                let exists =
                    is_model_valid(&self.models_dir.join(spec.filename), spec.min_expected_bytes);
                ModelFileProgress {
                    kind: spec.kind,
                    label: spec.label.to_string(),
                    filename: spec.filename.to_string(),
                    status: if exists {
                        FileDownloadStatus::Ready
                    } else {
                        FileDownloadStatus::Pending
                    },
                }
            })
            .collect();
        self.all_required_ready = self
            .files
            .iter()
            .all(|f| matches!(f.status, FileDownloadStatus::Ready));
    }

    pub fn overall_progress(&self) -> f32 {
        if self.files.is_empty() {
            return 1.0;
        }
        let mut sum = 0.0f32;
        for f in &self.files {
            sum += match &f.status {
                FileDownloadStatus::Ready => 1.0,
                FileDownloadStatus::Downloading { downloaded, total } => match total {
                    Some(t) if *t > 0 => (*downloaded as f32 / *t as f32).clamp(0.0, 0.99),
                    _ => 0.1,
                },
                FileDownloadStatus::Pending | FileDownloadStatus::Failed(_) => 0.0,
            };
        }
        (sum / self.files.len() as f32).clamp(0.0, 1.0)
    }

    #[allow(dead_code)]
    pub fn vad_path(&self) -> PathBuf {
        self.models_dir.join(SILERO_VAD_SPEC.filename)
    }

    #[allow(dead_code)]
    pub fn speaker_embedding_path(&self) -> PathBuf {
        self.models_dir.join(SPEAKER_EMBEDDING_SPEC.filename)
    }

    #[allow(dead_code)]
    pub fn whisper_path(&self, choice: WhisperModelChoice) -> PathBuf {
        self.models_dir.join(choice.filename())
    }
}

pub fn required_specs(whisper_choice: WhisperModelChoice) -> Vec<ModelSpec> {
    let whisper_spec = match whisper_choice {
        WhisperModelChoice::Base => WHISPER_BASE_SPEC,
        WhisperModelChoice::Small => WHISPER_SMALL_SPEC,
    };
    vec![SILERO_VAD_SPEC, SPEAKER_EMBEDDING_SPEC, whisper_spec]
}

pub fn is_model_valid(path: &Path, min_bytes: u64) -> bool {
    match std::fs::metadata(path) {
        Ok(meta) => meta.is_file() && meta.len() >= min_bytes,
        Err(_) => false,
    }
}

/// Checks `./models` and downloads any missing required models sequentially,
/// updating `progress_state` in real time so the egui UI can display download progress.
pub async fn ensure_models_downloaded(
    models_dir: PathBuf,
    whisper_choice: WhisperModelChoice,
    progress_state: Arc<RwLock<ModelDownloadState>>,
    repaint: Option<egui::Context>,
) -> Result<()> {
    tokio::fs::create_dir_all(&models_dir)
        .await
        .with_context(|| format!("Falha ao criar diretório de modelos: {}", models_dir.display()))?;

    let specs = required_specs(whisper_choice);

    {
        let mut st = progress_state.write();
        st.refresh_local_status(whisper_choice);
        if st.all_required_ready {
            st.is_downloading = false;
            st.last_error = None;
            return Ok(());
        }
        st.is_downloading = true;
        st.last_error = None;
    }
    if let Some(ctx) = &repaint {
        ctx.request_repaint();
    }

    let client = reqwest::Client::builder()
        .user_agent("vox-scribe/0.1")
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .context("Falha ao inicializar cliente HTTP para download de modelos")?;

    let mut any_error: Option<String> = None;

    for (idx, spec) in specs.iter().enumerate() {
        let dest = models_dir.join(spec.filename);
        if is_model_valid(&dest, spec.min_expected_bytes) {
            let mut st = progress_state.write();
            if let Some(f) = st.files.get_mut(idx) {
                f.status = FileDownloadStatus::Ready;
            }
            continue;
        }

        info!("Baixando modelo {} de {}", spec.filename, spec.url);
        {
            let mut st = progress_state.write();
            if let Some(f) = st.files.get_mut(idx) {
                f.status = FileDownloadStatus::Downloading {
                    downloaded: 0,
                    total: None,
                };
            }
        }
        if let Some(ctx) = &repaint {
            ctx.request_repaint();
        }

        match download_single_file(&client, spec, &dest, idx, &progress_state, repaint.as_ref()).await
        {
            Ok(()) => {
                info!("Modelo {} baixado com sucesso.", spec.filename);
                let mut st = progress_state.write();
                if let Some(f) = st.files.get_mut(idx) {
                    f.status = FileDownloadStatus::Ready;
                }
            }
            Err(err) => {
                let msg = format!("{err:#}");
                error!("Erro ao baixar {}: {}", spec.filename, msg);
                any_error = Some(format!("{}: {}", spec.filename, msg));
                let mut st = progress_state.write();
                if let Some(f) = st.files.get_mut(idx) {
                    f.status = FileDownloadStatus::Failed(msg);
                }
            }
        }
        if let Some(ctx) = &repaint {
            ctx.request_repaint();
        }
    }

    {
        let mut st = progress_state.write();
        st.is_downloading = false;
        st.all_required_ready = st
            .files
            .iter()
            .all(|f| matches!(f.status, FileDownloadStatus::Ready));
        st.last_error = any_error.clone();
    }
    if let Some(ctx) = &repaint {
        ctx.request_repaint();
    }

    if let Some(err) = any_error {
        anyhow::bail!("Falha ao baixar modelos obrigatórios: {err}");
    }

    Ok(())
}

async fn download_single_file(
    client: &reqwest::Client,
    spec: &ModelSpec,
    dest: &Path,
    idx: usize,
    progress_state: &Arc<RwLock<ModelDownloadState>>,
    repaint: Option<&egui::Context>,
) -> Result<()> {
    let response = client
        .get(spec.url)
        .send()
        .await
        .with_context(|| format!("Requisição falhou para {}", spec.url))?;

    if !response.status().is_success() {
        anyhow::bail!("HTTP {}", response.status());
    }

    let total_size = response.content_length();
    let part_path = dest.with_extension("part");
    if part_path.exists() {
        if let Err(e) = tokio::fs::remove_file(&part_path).await {
            warn!("Não foi possível limpar .part anterior: {e}");
        }
    }

    let mut file = tokio::fs::File::create(&part_path)
        .await
        .with_context(|| format!("Falha ao criar {}", part_path.display()))?;

    let mut stream = response.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_ui_update = std::time::Instant::now();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.context("Erro durante leitura de stream HTTP")?;
        file.write_all(&chunk)
            .await
            .context("Erro ao gravar arquivo de modelo")?;
        downloaded += chunk.len() as u64;

        if last_ui_update.elapsed().as_millis() >= 100 {
            {
                let mut st = progress_state.write();
                if let Some(f) = st.files.get_mut(idx) {
                    f.status = FileDownloadStatus::Downloading {
                        downloaded,
                        total: total_size,
                    };
                }
            }
            if let Some(ctx) = repaint {
                ctx.request_repaint();
            }
            last_ui_update = std::time::Instant::now();
        }
    }

    file.flush().await.context("Falha ao dar flush no arquivo")?;
    drop(file);

    if downloaded < spec.min_expected_bytes {
        let _ = tokio::fs::remove_file(&part_path).await;
        anyhow::bail!(
            "Arquivo baixado ({} bytes) menor que o esperado ({} bytes)",
            downloaded,
            spec.min_expected_bytes
        );
    }

    tokio::fs::rename(&part_path, dest)
        .await
        .with_context(|| format!("Falha ao mover {} para {}", part_path.display(), dest.display()))?;

    Ok(())
}
