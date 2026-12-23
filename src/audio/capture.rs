use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use crossbeam_channel::Sender;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

use crate::audio::AudioNormalizer;

#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub enum AudioSourceKind {
    #[cfg(target_os = "macos")]
    MacOsScreenCaptureKit,
    CpalLoopbackOutput,
    CpalInputDevice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioSourceOption {
    pub id: String,
    pub label: String,
    pub kind: AudioSourceKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicDeviceOption {
    pub id: String,
    pub label: String,
}

/// Lists system audio capture sources tailored for the current OS:
/// - macOS: Native ScreenCaptureKit (macOS 13+) + virtual audio devices (BlackHole, etc.)
/// - Windows: WASAPI loopback output devices
/// - Linux: PulseAudio/PipeWire monitor sources + input devices
pub fn list_system_audio_sources() -> Vec<AudioSourceOption> {
    let mut sources = Vec::new();

    #[cfg(target_os = "macos")]
    {
        sources.push(AudioSourceOption {
            id: "sck:default".to_string(),
            label: "Áudio do Sistema (ScreenCaptureKit - macOS 13+)".to_string(),
            kind: AudioSourceKind::MacOsScreenCaptureKit,
        });
    }

    let host = cpal::default_host();

    #[cfg(target_os = "windows")]
    {
        if let Some(default_out) = host.default_output_device() {
            if let Ok(name) = default_out.name() {
                sources.push(AudioSourceOption {
                    id: format!("out:{name}"),
                    label: format!("Padrão do Sistema (WASAPI Loopback): {name}"),
                    kind: AudioSourceKind::CpalLoopbackOutput,
                });
            }
        }
        if let Ok(outputs) = host.output_devices() {
            for dev in outputs {
                if let Ok(name) = dev.name() {
                    let id = format!("out:{name}");
                    if !sources.iter().any(|s| s.id == id) {
                        sources.push(AudioSourceOption {
                            id,
                            label: format!("Loopback (WASAPI): {name}"),
                            kind: AudioSourceKind::CpalLoopbackOutput,
                        });
                    }
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(inputs) = host.input_devices() {
            let mut monitors = Vec::new();
            let mut others = Vec::new();
            for dev in inputs {
                if let Ok(name) = dev.name() {
                    let lower = name.to_lowercase();
                    let is_monitor = lower.contains("monitor")
                        || lower.contains("pipewire")
                        || lower.contains("pulse");
                    let opt = AudioSourceOption {
                        id: format!("in:{name}"),
                        label: if is_monitor {
                            format!("Monitor do Sistema: {name}")
                        } else {
                            format!("Entrada de Áudio: {name}")
                        },
                        kind: AudioSourceKind::CpalInputDevice,
                    };
                    if is_monitor {
                        monitors.push(opt);
                    } else {
                        others.push(opt);
                    }
                }
            }
            sources.extend(monitors);
            sources.extend(others);
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(inputs) = host.input_devices() {
            for dev in inputs {
                if let Ok(name) = dev.name() {
                    let lower = name.to_lowercase();
                    let is_virtual = lower.contains("blackhole")
                        || lower.contains("soundflower")
                        || lower.contains("loopback")
                        || lower.contains("virtual")
                        || lower.contains("aggregate");
                    sources.push(AudioSourceOption {
                        id: format!("in:{name}"),
                        label: if is_virtual {
                            format!("Dispositivo Virtual (Loopback): {name}")
                        } else {
                            format!("Entrada cpal: {name}")
                        },
                        kind: AudioSourceKind::CpalInputDevice,
                    });
                }
            }
        }
    }

    if sources.is_empty() {
        sources.push(AudioSourceOption {
            id: "in:default".to_string(),
            label: "Dispositivo de Entrada Padrão".to_string(),
            kind: AudioSourceKind::CpalInputDevice,
        });
    }

    sources
}

pub fn list_microphone_devices() -> Vec<MicDeviceOption> {
    let mut mics = vec![MicDeviceOption {
        id: "mic:default".to_string(),
        label: "Microfone Padrão do Sistema".to_string(),
    }];
    let host = cpal::default_host();
    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            if let Ok(name) = dev.name() {
                mics.push(MicDeviceOption {
                    id: format!("mic:{name}"),
                    label: name,
                });
            }
        }
    }
    mics
}

/// Active audio capture handle. Dropping it stops both system and microphone streams.
pub struct CaptureSession {
    _system_stream: SystemStreamHandle,
    _mic_stream: Option<Stream>,
    paused: Arc<AtomicBool>,
}

#[cfg(target_os = "macos")]
struct MacOsSckHandle {
    stream: objc2::rc::Retained<objc2_screen_capture_kit::SCStream>,
    _output: objc2::rc::Retained<macos_sck::SckAudioOutput>,
    _queue: dispatch2::DispatchRetained<dispatch2::DispatchQueue>,
}

#[allow(dead_code)]
enum SystemStreamHandle {
    Cpal(Stream),
    #[cfg(target_os = "macos")]
    ScreenCaptureKit(MacOsSckHandle),
}

// `SCStream` manages an Objective-C/GCD dispatch stream that is safe to hold on the controller.
unsafe impl Send for SystemStreamHandle {}

impl Drop for SystemStreamHandle {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let SystemStreamHandle::ScreenCaptureKit(handle) = self {
            macos_sck::stop_stream(&handle.stream);
        }
    }
}

impl CaptureSession {
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub fn start(
        source: &AudioSourceOption,
        include_mic: bool,
        mic_id: Option<&str>,
        audio_tx: Sender<Vec<f32>>,
        live_level_cb: Arc<dyn Fn(f32) + Send + Sync>,
    ) -> Result<Self> {
        let paused = Arc::new(AtomicBool::new(false));
        let mic_ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::with_capacity(32_000)));

        let mic_stream = if include_mic {
            match start_mic_stream(mic_id, Arc::clone(&mic_ring), Arc::clone(&paused)) {
                Ok(s) => {
                    info!("Captura de microfone ativada e mixada ao pipeline");
                    Some(s)
                }
                Err(err) => {
                    warn!("Não foi possível abrir microfone ({err:#}); continuando apenas com áudio do sistema");
                    None
                }
            }
        } else {
            None
        };

        let system_stream = match source.kind {
            #[cfg(target_os = "macos")]
            AudioSourceKind::MacOsScreenCaptureKit => {
                start_macos_sck_stream(
                    include_mic,
                    Arc::clone(&mic_ring),
                    Arc::clone(&paused),
                    audio_tx,
                    live_level_cb,
                )?
            }
            AudioSourceKind::CpalLoopbackOutput => {
                let name = source.id.strip_prefix("out:").unwrap_or(&source.id);
                let stream = start_cpal_stream(
                    name,
                    true,
                    include_mic,
                    Arc::clone(&mic_ring),
                    Arc::clone(&paused),
                    audio_tx,
                    live_level_cb,
                )?;
                SystemStreamHandle::Cpal(stream)
            }
            AudioSourceKind::CpalInputDevice => {
                let name = source.id.strip_prefix("in:").unwrap_or(&source.id);
                let stream = start_cpal_stream(
                    name,
                    false,
                    include_mic,
                    Arc::clone(&mic_ring),
                    Arc::clone(&paused),
                    audio_tx,
                    live_level_cb,
                )?;
                SystemStreamHandle::Cpal(stream)
            }
        };

        Ok(Self {
            _system_stream: system_stream,
            _mic_stream: mic_stream,
            paused,
        })
    }
}

fn start_mic_stream(
    mic_id: Option<&str>,
    mic_ring: Arc<Mutex<VecDeque<f32>>>,
    paused: Arc<AtomicBool>,
) -> Result<Stream> {
    let host = cpal::default_host();
    let device = match mic_id {
        Some(id) if id != "mic:default" => {
            let target_name = id.strip_prefix("mic:").unwrap_or(id);
            host.input_devices()?
                .find(|d| d.name().map(|n| n == target_name).unwrap_or(false))
                .or_else(|| host.default_input_device())
                .context("Nenhum microfone disponível")?
        }
        _ => host
            .default_input_device()
            .context("Nenhum microfone padrão encontrado")?,
    };

    let supported = device
        .default_input_config()
        .context("Falha ao obter configuração padrão do microfone")?;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();
    let normalizer = Arc::new(Mutex::new(AudioNormalizer::new(
        config.sample_rate.0,
        config.channels as usize,
    )?));

    let err_fn = |err| error!("Erro no stream do microfone: {err}");

    let stream = build_input_stream_for_format(
        &device,
        &config,
        sample_format,
        move |interleaved: &[f32]| {
            if paused.load(Ordering::Relaxed) {
                return;
            }
            if let Ok(mono_16k) = normalizer.lock().push_interleaved(interleaved) {
                if !mono_16k.is_empty() {
                    let mut ring = mic_ring.lock();
                    ring.extend(mono_16k);
                    while ring.len() > 48_000 {
                        ring.pop_front();
                    }
                }
            }
        },
        err_fn,
    )?;

    stream.play().context("Falha ao iniciar stream do microfone")?;
    Ok(stream)
}

fn start_cpal_stream(
    device_name: &str,
    is_output_loopback: bool,
    mix_mic: bool,
    mic_ring: Arc<Mutex<VecDeque<f32>>>,
    paused: Arc<AtomicBool>,
    audio_tx: Sender<Vec<f32>>,
    live_level_cb: Arc<dyn Fn(f32) + Send + Sync>,
) -> Result<Stream> {
    let host = cpal::default_host();

    let (device, sample_format, config): (cpal::Device, SampleFormat, StreamConfig) =
        if is_output_loopback {
            let dev = host
                .output_devices()?
                .find(|d| d.name().map(|n| n == device_name).unwrap_or(false))
                .or_else(|| host.default_output_device())
                .context("Dispositivo de saída loopback não encontrado")?;
            let cfg = dev
                .default_output_config()
                .context("Falha ao obter configuração de saída para loopback")?;
            let fmt = cfg.sample_format();
            (dev, fmt, cfg.into())
        } else {
            let dev = if device_name == "default" {
                host.default_input_device()
                    .context("Nenhum dispositivo de entrada padrão encontrado")?
            } else {
                host.input_devices()?
                    .find(|d| d.name().map(|n| n == device_name).unwrap_or(false))
                    .or_else(|| host.default_input_device())
                    .context("Dispositivo de entrada de áudio não encontrado")?
            };
            let cfg = dev
                .default_input_config()
                .context("Falha ao obter configuração de entrada")?;
            let fmt = cfg.sample_format();
            (dev, fmt, cfg.into())
        };

    info!(
        "Iniciando captura cpal em '{}' ({} Hz, {} canais, loopback={})",
        device.name().unwrap_or_default(),
        config.sample_rate.0,
        config.channels,
        is_output_loopback
    );

    let normalizer = Arc::new(Mutex::new(AudioNormalizer::new(
        config.sample_rate.0,
        config.channels as usize,
    )?));

    let err_fn = |err| error!("Erro no stream de captura cpal: {err}");

    let stream = build_input_stream_for_format(
        &device,
        &config,
        sample_format,
        move |interleaved: &[f32]| {
            if paused.load(Ordering::Relaxed) {
                live_level_cb(0.0);
                return;
            }
            if let Ok(mut mono_16k) = normalizer.lock().push_interleaved(interleaved) {
                if !mono_16k.is_empty() {
                    if mix_mic {
                        mix_with_mic_ring(&mut mono_16k, &mic_ring);
                    }
                    let rms = compute_rms(&mono_16k);
                    live_level_cb(rms);
                    let _ = audio_tx.try_send(mono_16k);
                }
            }
        },
        err_fn,
    )?;

    stream.play().context("Falha ao iniciar reprodução/captura do stream cpal")?;
    Ok(stream)
}

fn build_input_stream_for_format<F, E>(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    mut on_f32: F,
    err_cb: E,
) -> Result<Stream>
where
    F: FnMut(&[f32]) + Send + 'static,
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| on_f32(data),
            err_cb,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                let buf: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                on_f32(&buf);
            },
            err_cb,
            None,
        )?,
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                let buf: Vec<f32> = data
                    .iter()
                    .map(|&s| (s as f32 - 32768.0) / 32768.0)
                    .collect();
                on_f32(&buf);
            },
            err_cb,
            None,
        )?,
        SampleFormat::I32 => device.build_input_stream(
            config,
            move |data: &[i32], _| {
                let buf: Vec<f32> = data.iter().map(|&s| s as f32 / 2_147_483_648.0).collect();
                on_f32(&buf);
            },
            err_cb,
            None,
        )?,
        other => anyhow::bail!("Formato de amostra não suportado pelo cpal: {other:?}"),
    };
    Ok(stream)
}

#[cfg(target_os = "macos")]
mod macos_sck {
    use super::*;
    use block2::RcBlock;
    use dispatch2::DispatchQueue;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{define_class, AnyThread, DefinedClass, Message};
    use objc2_core_audio_types::{AudioBuffer, AudioBufferList};
    use objc2_core_foundation::CFRetained;
    use objc2_core_media::{
        kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, CMBlockBuffer, CMSampleBuffer,
    };
    use objc2_foundation::{NSArray, NSError, NSObject, NSObjectProtocol};
    use objc2_screen_capture_kit::{
        SCContentFilter, SCDisplay, SCShareableContent, SCStream, SCStreamConfiguration,
        SCStreamOutput, SCStreamOutputType, SCWindow,
    };
    use std::ptr::NonNull;
    use std::sync::mpsc;
    use std::time::Duration;

    pub struct AudioOutputIvars {
        normalizer: Arc<Mutex<AudioNormalizer>>,
        mix_mic: bool,
        mic_ring: Arc<Mutex<VecDeque<f32>>>,
        paused: Arc<AtomicBool>,
        audio_tx: Sender<Vec<f32>>,
        live_level_cb: Arc<dyn Fn(f32) + Send + Sync>,
    }

    define_class!(
        #[unsafe(super(NSObject))]
        #[ivars = AudioOutputIvars]
        pub struct SckAudioOutput;

        unsafe impl NSObjectProtocol for SckAudioOutput {}

        unsafe impl SCStreamOutput for SckAudioOutput {
            #[allow(non_snake_case)]
            #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
            unsafe fn stream_didOutputSampleBuffer_ofType(
                &self,
                _stream: &SCStream,
                sample_buffer: &CMSampleBuffer,
                r#type: SCStreamOutputType,
            ) {
                if r#type != SCStreamOutputType::Audio {
                    return;
                }
                let ivars = self.ivars();
                if ivars.paused.load(Ordering::Relaxed) {
                    (ivars.live_level_cb)(0.0);
                    return;
                }

                let mut needed_size: usize = 0;
                let status = sample_buffer.audio_buffer_list_with_retained_block_buffer(
                    &mut needed_size,
                    std::ptr::null_mut(),
                    0,
                    None,
                    None,
                    kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
                    std::ptr::null_mut(),
                );
                if status != 0 || needed_size < std::mem::size_of::<AudioBufferList>() {
                    return;
                }

                // Alocação alinhada em u64 (8 bytes, suficiente para u32/ptr; buffers internos usam Assure16ByteAlignment).
                let word_count = (needed_size + 7) / 8;
                let mut storage = vec![0u64; word_count];
                let abl_ptr = storage.as_mut_ptr() as *mut AudioBufferList;
                let mut block_buf_raw: *mut CMBlockBuffer = std::ptr::null_mut();

                let status = sample_buffer.audio_buffer_list_with_retained_block_buffer(
                    std::ptr::null_mut(),
                    abl_ptr,
                    needed_size,
                    None,
                    None,
                    kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
                    &mut block_buf_raw,
                );

                // Garante liberação do CMBlockBuffer retido ao sair do escopo.
                let _block_guard = NonNull::new(block_buf_raw)
                    .map(|ptr| CFRetained::from_raw(ptr));

                if status != 0 {
                    return;
                }

                let abl = &*abl_ptr;
                let count = abl.mNumberBuffers as usize;
                let buffers_ptr = &abl.mBuffers as *const AudioBuffer;

                let mut planar_slices: Vec<&[f32]> = Vec::new();
                let mut single_interleaved: Option<&[f32]> = None;

                if count == 1 {
                    let buf = &*buffers_ptr;
                    if !buf.mData.is_null() && buf.mDataByteSize >= 4 {
                        let sample_count = buf.mDataByteSize as usize / std::mem::size_of::<f32>();
                        single_interleaved = Some(std::slice::from_raw_parts(
                            buf.mData as *const f32,
                            sample_count,
                        ));
                    }
                } else if count > 1 {
                    for i in 0..count {
                        let buf = &*buffers_ptr.add(i);
                        if !buf.mData.is_null() && buf.mDataByteSize >= 4 {
                            let sample_count =
                                buf.mDataByteSize as usize / std::mem::size_of::<f32>();
                            planar_slices.push(std::slice::from_raw_parts(
                                buf.mData as *const f32,
                                sample_count,
                            ));
                        }
                    }
                }

                let mono_res = if let Some(interleaved) = single_interleaved {
                    ivars.normalizer.lock().push_interleaved(interleaved)
                } else if !planar_slices.is_empty() {
                    ivars.normalizer.lock().push_planar(&planar_slices)
                } else {
                    return;
                };

                if let Ok(mut mono_16k) = mono_res {
                    if !mono_16k.is_empty() {
                        if ivars.mix_mic {
                            mix_with_mic_ring(&mut mono_16k, &ivars.mic_ring);
                        }
                        let rms = compute_rms(&mono_16k);
                        (ivars.live_level_cb)(rms);
                        let _ = ivars.audio_tx.try_send(mono_16k);
                    }
                }
            }
        }
    );

    impl SckAudioOutput {
        fn new(ivars: AudioOutputIvars) -> Retained<Self> {
            let this = Self::alloc().set_ivars(ivars);
            unsafe { objc2::msg_send![super(this), init] }
        }
    }

    fn fetch_primary_display() -> Result<Retained<SCDisplay>> {
        let (tx, rx) = mpsc::sync_channel::<Result<Retained<SCDisplay>>>(1);
        let handler = RcBlock::new(
            move |content: *mut SCShareableContent, error: *mut NSError| {
                let res = unsafe {
                    if let Some(err) = error.as_ref() {
                        Err(anyhow::anyhow!(
                            "Falha ao obter SCShareableContent (verifique permissão de Gravação de Tela e Áudio): {}",
                            err.localizedDescription()
                        ))
                    } else if let Some(content) = content.as_ref() {
                        let displays = content.displays();
                        displays
                            .firstObject_unchecked()
                            .map(SCDisplay::retain)
                            .context("Nenhum display encontrado no macOS para captura via ScreenCaptureKit")
                    } else {
                        Err(anyhow::anyhow!(
                            "SCShareableContent retornou nulo sem erro explícito"
                        ))
                    }
                };
                let _ = tx.send(res);
            },
        );

        unsafe {
            SCShareableContent::getShareableContentWithCompletionHandler(&handler);
        }

        rx.recv_timeout(Duration::from_secs(10))
            .context("Timeout aguardando SCShareableContent no macOS")?
    }

    pub fn stop_stream(stream: &SCStream) {
        let (tx, rx) = mpsc::sync_channel::<()>(1);
        let handler = RcBlock::new(move |error: *mut NSError| {
            unsafe {
                if let Some(err) = error.as_ref() {
                    warn!(
                        "Erro ao parar ScreenCaptureKit stream: {}",
                        err.localizedDescription()
                    );
                }
            }
            let _ = tx.send(());
        });
        unsafe {
            stream.stopCaptureWithCompletionHandler(Some(&handler));
        }
        let _ = rx.recv_timeout(Duration::from_secs(2));
    }

    pub fn start_stream(
        mix_mic: bool,
        mic_ring: Arc<Mutex<VecDeque<f32>>>,
        paused: Arc<AtomicBool>,
        audio_tx: Sender<Vec<f32>>,
        live_level_cb: Arc<dyn Fn(f32) + Send + Sync>,
    ) -> Result<MacOsSckHandle> {
        let display = fetch_primary_display()?;
        let excluded_windows: Retained<NSArray<SCWindow>> = NSArray::from_slice(&[]);

        let filter = unsafe {
            SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                &display,
                &excluded_windows,
            )
        };

        let config = unsafe {
            let cfg = SCStreamConfiguration::new();
            cfg.setWidth(64);
            cfg.setHeight(64);
            cfg.setCapturesAudio(true);
            cfg.setExcludesCurrentProcessAudio(true);
            cfg.setSampleRate(48_000);
            cfg.setChannelCount(2);
            cfg
        };

        let stream = unsafe {
            SCStream::initWithFilter_configuration_delegate(SCStream::alloc(), &filter, &config, None)
        };

        let normalizer = Arc::new(Mutex::new(AudioNormalizer::new(48_000, 2)?));
        let output = SckAudioOutput::new(AudioOutputIvars {
            normalizer,
            mix_mic,
            mic_ring,
            paused,
            audio_tx,
            live_level_cb,
        });
        let queue = DispatchQueue::new("com.voxscribe.sck-audio", None);

        unsafe {
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    ProtocolObject::from_ref(&*output),
                    SCStreamOutputType::Audio,
                    Some(&queue),
                )
                .map_err(|e| {
                    anyhow::anyhow!(
                        "Falha ao registrar handler de áudio ScreenCaptureKit: {}",
                        e.localizedDescription()
                    )
                })?;
        }

        let (tx, rx) = mpsc::sync_channel::<Result<()>>(1);
        let start_handler = RcBlock::new(move |error: *mut NSError| {
            let res = unsafe {
                if let Some(err) = error.as_ref() {
                    Err(anyhow::anyhow!(
                        "Falha ao iniciar captura ScreenCaptureKit: {}",
                        err.localizedDescription()
                    ))
                } else {
                    Ok(())
                }
            };
            let _ = tx.send(res);
        });

        unsafe {
            stream.startCaptureWithCompletionHandler(Some(&start_handler));
        }

        rx.recv_timeout(Duration::from_secs(10))
            .context("Timeout ao iniciar captura ScreenCaptureKit")??;

        info!("Captura nativa ScreenCaptureKit (macOS via objc2) iniciada");
        Ok(MacOsSckHandle {
            stream,
            _output: output,
            _queue: queue,
        })
    }
}

#[cfg(target_os = "macos")]
fn start_macos_sck_stream(
    mix_mic: bool,
    mic_ring: Arc<Mutex<VecDeque<f32>>>,
    paused: Arc<AtomicBool>,
    audio_tx: Sender<Vec<f32>>,
    live_level_cb: Arc<dyn Fn(f32) + Send + Sync>,
) -> Result<SystemStreamHandle> {
    let handle = macos_sck::start_stream(mix_mic, mic_ring, paused, audio_tx, live_level_cb)?;
    Ok(SystemStreamHandle::ScreenCaptureKit(handle))
}

fn mix_with_mic_ring(sys_mono: &mut [f32], mic_ring: &Arc<Mutex<VecDeque<f32>>>) {
    let mut ring = mic_ring.lock();
    for sample in sys_mono.iter_mut() {
        let mic_sample = ring.pop_front().unwrap_or(0.0);
        let combined = *sample + mic_sample;
        *sample = if combined.abs() > 0.95 {
            combined.tanh()
        } else {
            combined
        };
    }
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}
