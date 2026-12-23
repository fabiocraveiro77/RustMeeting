# Especificação de Arquitetura e Prompt de Desenvolvimento: Meeting Transcriber & Diarizer (Rust)

> **Instrução de Uso:** Este documento contém a definição completa do sistema e o prompt estruturado ao final. Você pode entregá-lo diretamente ao `agy-cli` para iniciar a geração da estrutura do projeto e do código-fonte.

---

## 1. Visão Geral do Projeto
Desenvolver uma aplicação desktop multiplataforma (**Windows, macOS e Linux**) escrita em **Rust**, capaz de capturar o áudio do sistema em tempo real (*loopback*) ou processar arquivos de áudio locais (`.mp3`, `.wav`), realizar a **transcrição automática (ASR)**, executar **diarização de falantes** (identificando quem está falando), permitir a renomeação dinâmica dos participantes e extrair **Action Items (tarefas)** atribuídas a cada participante ao final da reunião.

---

## 2. Requisitos Funcionais (RF)

1. **Captura de Áudio do Sistema (Cross-Platform):**
   - Capturar o fluxo de saída de áudio padrão do sistema operacional (áudio de navegadores como Chrome/Edge/Firefox e apps como Teams, Zoom, Meet, Discord).
   - Suporte opcional para mixar o microfone local do usuário junto com o áudio do sistema para que a própria voz do usuário também seja transcrita e diarizada.
2. **Modos de Operação:**
   - **Modo Real-Time (*On-the-fly*):** Captura contínua, processamento em *chunks* (janela deslizante com VAD - *Voice Activity Detection*), exibindo a transcrição e os falantes na tela quase em tempo real.
   - **Modo Offline (Arquivo):** Upload/seleção de arquivos `.mp3` e `.wav` para processamento em lote com barra de progresso.
3. **Transcrição e Diarização de Falantes (*Speaker Diarization*):**
   - Segmentação de fala e extração de *voice embeddings* (assinatura vocal).
   - Atribuição automática de rótulos sequenciais: `"Participante A"`, `"Participante B"`, `"Participante C"`, etc.
   - **Tratamento de Sobreposição / Baixa Confiança:** Caso ocorra fala simultânea (*crosstalk*) ou a distância de cosseno do *embedding* vocal esteja abaixo do limiar de confiança estabelecido, o trecho deve ser obrigatoriamente marcado como **`"Não reconhecido"`**.
4. **Interface Visual (GUI) e Gestão de Participantes:**
   - Painel lateral com a **Lista de Participantes** detectados na sessão atual (incluindo `"Não reconhecido"` como categoria fixa de filtro/visualização).
   - **Renomeação em Lote:** Ao alterar o nome de `"Participante A"` para `"João Silva"` na lista lateral, todas as ocorrências passadas e futuras na transcrição e no resumo de tarefas devem ser atualizadas reativamente.
   - Controles de Gravação (Iniciar, Pausar, Parar), Seletor de Dispositivo de Áudio, Importador de Arquivo e Botão de Exportação (Markdown, TXT, JSON).
5. **Extração Inteligente de Tarefas (*Action Items*):**
   - Ao finalizar a reunião (ou ao concluir o processamento do arquivo), executar um pipeline de análise de texto (via LLM local leve ou API configurável/heurística estruturada) para gerar um bloco final: **"Tarefas a Seguir por Participante"**, agrupando as responsabilidades detectadas sob o nome atualizado de cada integrante.

---

## 3. Stack Tecnológica Recomendada (Ecossistema Rust)

Para garantir performance nativa, execução offline de modelos de IA e compatibilidade entre Windows, macOS e Linux:

- **Framework de UI:** `egui` + `eframe` (100% Rust, leve, imediato, sem sobrecarga de WebView e com excelente suporte multiplataforma) ou `Tauri v2` (caso prefira frontend web). *Recomendação padrão para o agente: `eframe` (`egui`) pela facilidade de empacotamento binário único.*
- **Captura e Decodificação de Áudio:**
  - `cpal`: Captura de áudio multiplataforma (WASAPI Loopback no Windows, PulseAudio/PipeWire Monitor no Linux).
  - `screencapturekit` (ou instruções de roteamento virtual CoreAudio/BlackHole fallback): Para captura nativa de áudio do sistema no macOS 13+.
  - `symphonia`: Decodificação pura em Rust para arquivos `.mp3` e `.wav`.
  - `rubato`: Resampling de áudio de alta qualidade (conversão obrigatória para **16kHz, Mono, f32**, padrão exigido pelos modelos Whisper e Diarization).
- **Motor de IA / Inferência (Local & Rápido):**
  - `whisper-rs` (bindings para `whisper.cpp` com suporte a aceleração Metal no Mac, CUDA/Vulkan no Windows/Linux e CPU AVX2): Para transcrição multilíngue (Português/Inglês).
  - `ort` (ONNX Runtime para Rust): Para rodar modelos leves de **VAD** (`silero_vad.onnx`) e **Speaker Embedding** (`wespeaker` / `ecapa-tdnn` / `pyannote-embedding.onnx`).
- **Clusterização de Falantes:**
  - Cálculo de similaridade de cosseno em tempo real + clusterização aglomerativa hierárquica (AHC) ou *Online Centroid Clustering* com limiar de rejeição (*threshold*) para classificar falas ambíguas como `"Não reconhecido"`.
- **Extração de Tarefas (Pós-processamento):**
  - Suporte híbrido via `reqwest` + `tokio`: Permite configurar uma chave de API OpenAI-compatible ou rodar um modelo local (ex: Ollama / `llama-cpp-2` com modelo pequeno como Llama-3.2-3B / Qwen-2.5-3B) para extrair tarefas em JSON estruturado e formatar por participante.

---

## 4. Arquitetura do Sistema

```text
+-------------------------------------------------------------------+
|                        INTERFACE VISUAL (egui)                    |
|  [Controles: Rec/Stop/Open] | [Lista Participantes] | [Exportar]  |
|  [Feed de Transcrição em Tempo Real]  |  [Painel de Tarefas]      |
+-------------------------------------------------------------------+
          ^                                      |
          | (Canais MPSC / Tokio)                v (Comandos)
+-------------------------------------------------------------------+
|                     ORQUESTRADOR DE PIPELINE                      |
|  - Gerenciador de Estado (Sessão, Mapa de Nomes, Segmentos)       |
|  - RingBuffer de Áudio (16kHz Mono f32)                           |
+-------------------------------------------------------------------+
      ^                                                  ^
      |                                                  |
+---------------------------+  +------------------------------------+
|  INGESTÃO DE ÁUDIO        |  |  MOTOR DE IA & NLP                 |
|  - System Loopback (cpal) |  |  1. Silero VAD (Detecção de Voz)    |
|  - Mic Mix (opcional)     |  |  2. Speaker Embedding (ONNX)       |
|  - File Decoder (MP3/WAV) |  |     -> Match / Novo / Não Reconh.  |
|  - Resampler (rubato)     |  |  3. Whisper-rs (Speech-to-Text)    |
+---------------------------+  |  4. Task Extractor (LLM / Prompt)  |
                               +------------------------------------+
```

---

## 5. Prompt Pronto para o `agy-cli`

Copie e envie o bloco abaixo diretamente para o `agy-cli`:

```text
Atue como um Engenheiro de Software Sênior especialista em Rust, processamento de áudio em tempo real e inferência de Machine Learning local.

Crie um projeto completo e funcional em Rust chamado `vox-scribe` que capture o áudio corrente do sistema operacional (reuniões em navegadores ou aplicativos desktop) ou leia arquivos de áudio gravados (`.mp3` e `.wav`), realizando transcrição com identificação de falantes (diarização) e extração final de tarefas por participante.

### Requisitos Técnicos e Funcionais Obrigatórios:

1. **Multiplataforma (Windows, macOS e Linux):**
   - Configure o `Cargo.toml` com dependências compatíveis com Windows (WASAPI loopback), Linux (PulseAudio/PipeWire monitor) e macOS (suporte a captura de áudio do sistema / dispositivos virtuais via `cpal` e `screencapturekit` condicional por `cfg(target_os)`).
   - Implemente um pipeline de resampling (`rubato`) e decodificação (`symphonia`) que converta qualquer fonte de áudio (sistema, microfone ou arquivo `.mp3`/`.wav`) para o formato padrão interno: `16000 Hz, Mono, PCM f32`.

2. **Diarização de Falantes e Tratamento de Sobreposição:**
   - Utilize `ort` (ONNX Runtime) para carregar modelos de VAD (Silero VAD) e extração de embeddings vocais (ex: ECAPA-TDNN / WeSpeaker ONNX).
   - Implemente um gerenciador de identidades vocais (`SpeakerTracker`) baseado em similaridade de cosseno:
     - Novos falantes identificados com alta confiança devem receber automaticamente rótulos sequenciais: `"Participante A"`, `"Participante B"`, `"Participante C"`, etc.
     - **Regra Crítica:** Se a janela de áudio contiver fala sobreposta (múltiplos picos de energia/baixa margem de diferença entre dois centroides conhecidos) ou se a similaridade de cosseno estiver abaixo do limiar de confiança configurável (ex: `< 0.65`), o segmento DEVE ser rotulado estritamente como `"Não reconhecido"`.
   - Utilize `whisper-rs` para transcrever cada segmento de fala detectado.

3. **Interface Gráfica (GUI) com `eframe` (`egui`):**
   - **Barra Superior:** Botões para "Gravar Áudio do Sistema", "Pausar", "Finalizar Reunião", "Importar Áudio (.mp3/.wav)", seletor de dispositivo de áudio e opção "Incluir meu Microfone".
   - **Painel Esquerdo (Lista de Participantes):**
     - Exibe todos os participantes detectados na sessão (`Participante A`, `Participante B`, etc.) e a contagem de falas/tempo de cada um.
     - Cada item deve ter um campo de texto editável. Ao renomear `"Participante A"` para `"Carlos"`, todas as falas na transcrição e as tarefas associadas devem refletir o novo nome imediatamente (usando um ID interno imutável mapeado para o `display_name`).
     - O rótulo `"Não reconhecido"` deve aparecer separado como indicador de trechos ambíguos, permitindo filtrar ou revisar esses trechos.
   - **Painel Central (Transcrição):**
     - Feed rolável com timestamp `[MM:SS]`, badge colorido com o nome atual do participante (ou destaque em amarelo/vermelho para `"Não reconhecido"`) e o texto transcrito. Permitir também reatribuir manualmente um trecho `"Não reconhecido"` para um participante existente via menu de contexto/dropdown.
   - **Painel Inferior/Aba Final (Tarefas a Seguir por Participante):**
     - Executado automaticamente ao clicar em "Finalizar Reunião" ou ao término da transcrição offline.
     - Consolida a transcrição usando os nomes atualizados dos participantes e extrai as ações/tarefas (Action Items) agrupadas por pessoa (via cliente HTTP assíncrono compatível com API OpenAI/Ollama local configurável nas preferências da UI, com fallback para extrator baseado em regras/palavras-chave de compromisso em português/inglês caso esteja 100% offline sem LLM).
   - **Exportação:** Botão para salvar a transcrição completa + lista de tarefas em `.md` ou `.json`.

4. **Estrutura de Diretórios e Qualidade de Código:**
   - Organize o código de forma modular em `src/`:
     - `main.rs` (inicialização do runtime Tokio e janela `eframe`)
     - `audio/capture.rs` (captura loopback multiplataforma + mixagem opcional de mic)
     - `audio/file_loader.rs` (leitura de MP3/WAV via `symphonia` e resampling via `rubato`)
     - `ml/vad.rs` (detecção de atividade de voz)
     - `ml/diarizer.rs` (extração de embeddings ONNX, clusterização online e detecção de `"Não reconhecido"`)
     - `ml/transcriber.rs` (integração com `whisper-rs`)
     - `nlp/tasks.rs` (extração de tarefas por participante ao final da sessão)
     - `state.rs` (estado reativo da sessão, mapeamento ID -> Nome do Participante, segmentos)
     - `ui/app.rs` (interface completa em `egui`)
   - Inclua um script ou módulo de download automático (`models/downloader.rs`) que verifique na inicialização se os arquivos de modelo (`ggml-base.bin` ou `small`, `silero_vad.onnx`, `speaker_embedding.onnx`) existem na pasta `./models` e os baixe automaticamente caso estejam ausentes, exibindo o progresso na UI.
   - Gere todos os arquivos completos, sem placeholders ou `todo!()`, prontos para compilar com `cargo build --release`, além de um `README.md` explicando quaisquer dependências de sistema necessárias em cada OS (ex: `libasound2-dev` no Linux, permissões de gravação de tela/áudio no macOS).
```