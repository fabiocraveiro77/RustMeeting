use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

use vox_scribe::ui::app::VoxScribeApp;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Falha ao inicializar runtime Tokio");

    let runtime_handle = runtime.handle().clone();
    let models_dir = PathBuf::from("models");

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 800.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("VoxScribe — Transcrição & Diarização de Reuniões"),
        ..Default::default()
    };

    eframe::run_native(
        "VoxScribe",
        native_options,
        Box::new(move |cc| Ok(Box::new(VoxScribeApp::new(cc, runtime_handle, models_dir)))),
    )
}
