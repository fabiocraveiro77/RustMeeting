# VoxScribe (`vox-scribe`)

Aplicação desktop multiplataforma (**Windows, macOS e Linux**) escrita em **Rust** para captura de áudio do sistema em tempo real (*loopback*) ou processamento offline de arquivos (`.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`), com **transcrição automática (`whisper-rs`)**, **diarização de falantes via ONNX (`ort`)**, tratamento rigoroso de sobreposição/baixa confiança (`"Não reconhecido"`) e **extração de tarefas por participante** ao final da reunião.

---

## Principais Recursos

- **Captura Multiplataforma + Mixagem de Microfone:**
  - **Windows:** WASAPI Loopback nativo via `cpal` diretamente nos dispositivos de saída padrão/selecionados.
  - **Linux:** Fontes `.monitor` do PulseAudio / PipeWire via `cpal`.
  - **macOS (13+):** Captura nativa do áudio do sistema via **ScreenCaptureKit** (`objc2-screen-capture-kit`, sem necessidade de SwiftPM/Xcode completo) + suporte a dispositivos virtuais via `cpal` (BlackHole, Soundflower, Loopback).
  - **Normalização Universal:** Qualquer fonte (sistema, microfone ou arquivo) é decodificada (`symphonia`) e convertida (`rubato` sinc resampler) para **`16000 Hz, Mono, PCM f32`**.
- **Diarização e Regra de Sobreposição / Baixa Confiança:**
  - **Silero VAD v5 (`silero_vad.onnx`)**: Segmentação de fala com pre-roll e hangover.
  - **WeSpeaker ResNet34-LM (`speaker_embedding.onnx`)**: Extração de *voice embeddings* (Kaldi 80-dim Log-Mel Fbank + CMN em Rust).
  - **`SpeakerTracker`:** Clusterização online por similaridade de cosseno atribuindo `"Participante A"`, `"Participante B"`, `"Participante C"`, etc.
  - **Rejeição Rigorosa:** Segmentos com fala sobreposta (divergência entre subjanelas/picos múltiplos ou baixa margem entre dois centroides conhecidos) ou similaridade abaixo do limiar configurável (padrão `< 0.65`) são rotulados estritamente como **`"Não reconhecido"`**.
- **Interface Gráfica (`eframe` / `egui`):**
  - Renomeação reativa em tempo real (ID interno imutável -> `display_name`) refletida instantaneamente na transcrição, tarefas e exportações.
  - Reatribuição manual de trechos `"Não reconhecido"` via dropdown inline ou menu de contexto (botão direito).
  - Filtro dedicado para revisar trechos `"Não reconhecido"` ou isolar um participante específico.
  - Extração automática de **Tarefas a Seguir por Participante** via LLM (OpenAI-compatible ou Ollama local) com fallback 100% offline baseado em regras em Português e Inglês.
  - Exportação completa em **`.md` (Markdown)** e **`.json`**.
- **Download Automático de Modelos:**
  - Na inicialização, verifica `./models` e baixa automaticamente `silero_vad.onnx`, `speaker_embedding.onnx` e `ggml-base.bin` (ou `ggml-small.bin`) exibindo progresso na interface.

---

## Dependências de Sistema por Plataforma

### macOS
- **Xcode Command Line Tools:** `xcode-select --install`
- **CMake & Clang** (necessários para compilar `whisper-rs` / `whisper.cpp`):
  ```bash
  brew install cmake
  ```
- **Permissões de Sistema (macOS 13+):**
  - Ao iniciar a captura via ScreenCaptureKit pela primeira vez, conceda permissão em **Ajustes do Sistema → Privacidade e Segurança → Gravação de Tela e Áudio do Sistema**.
  - Caso utilize captura com microfone ativada, conceda também permissão de **Microfone**.
  - Alternativamente, você pode instalar o [BlackHole 2ch](https://existential.audio/blackhole/) e selecioná-lo como dispositivo virtual no seletor da barra superior.

### Linux (Ubuntu / Debian / Fedora / Arch)
- Bibliotecas de desenvolvimento de áudio, compilação C/C++ e GTK/dialogos (`rfd` / `cpal` / `whisper-rs`):
  - **Ubuntu / Debian:**
    ```bash
    sudo apt update
    sudo apt install -y build-essential cmake pkg-config clang libclang-dev \
      libasound2-dev libpulse-dev libgtk-3-dev libssl-dev
    ```
  - **Fedora:**
    ```bash
    sudo dnf install -y gcc-c++ cmake pkgconfig clang-devel \
      alsa-lib-devel pulseaudio-libs-devel gtk3-devel openssl-devel
    ```
- **Dica PipeWire/PulseAudio:** Certifique-se de que `pipewire-pulse` ou `pulseaudio` esteja ativo para que as fontes `Monitor of ...` apareçam no seletor de dispositivos.

### Windows
- **Visual Studio Build Tools 2022** com o workload *"Desenvolvimento para desktop com C++"* (inclui MSVC e CMake) ou `cmake` no `PATH`.
- **LLVM / Clang** (caso `bindgen` do `whisper-rs` solicite `LIBCLANG_PATH`, instale via `winget install LLVM.LLVM`).
- A captura de áudio do sistema funciona nativamente via **WASAPI Loopback** sem necessidade de drivers virtuais extras.

---

## Como Compilar e Executar

```bash
# Compilar em modo release
cargo build --release

# Executar
cargo run --release
```

Na primeira execução (com conexão à internet), os modelos necessários serão baixados automaticamente para a pasta `./models/`:
- `models/silero_vad.onnx`
- `models/speaker_embedding.onnx`
- `models/ggml-base.bin` (ou `models/ggml-small.bin` caso selecionado nas Preferências)

---

## Estrutura do Projeto

```text
src/
├── main.rs               # Runtime Tokio e inicialização da janela eframe
├── state.rs              # Estado reativo, ID imutável -> display_name, exportação .md/.json
├── audio/
│   ├── mod.rs            # AudioNormalizer (downmix + rubato resampling para 16kHz Mono f32)
│   ├── capture.rs        # Captura loopback multiplataforma + mixagem opcional de microfone
│   └── file_loader.rs    # Decodificação MP3/WAV/FLAC/OGG via symphonia
├── ml/
│   ├── mod.rs
│   ├── vad.rs            # Silero VAD v5 (ort) + SpeechSegmenter com pre-roll/hangover
│   ├── diarizer.rs       # Fbank Kaldi 80-dim, embeddings ONNX, SpeakerTracker e detecção de sobreposição
│   ├── transcriber.rs    # Integração whisper-rs
│   └── pipeline.rs       # Orquestrador assíncrono em thread dedicada
├── models/
│   ├── mod.rs
│   └── downloader.rs     # Verificação e download automático dos modelos com progresso na UI
├── nlp/
│   ├── mod.rs
│   └── tasks.rs          # Extrator de tarefas via OpenAI/Ollama + fallback heurístico PT/EN
└── ui/
    ├── mod.rs
    └── app.rs            # Interface completa em egui
```

---

## Testes Unitários

Para executar os testes das regras de diarização (`SpeakerTracker`), normalização de áudio (`rubato`), extração de tarefas (PT/EN) e estado/exportação:

```bash
cargo test
```
