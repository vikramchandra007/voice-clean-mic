//! 100% Pure-Rust In-Process Live Voice Translation bridge:
//! runs `voice_runtime::PureRustTranslationRuntime` directly inside `Voice.exe` (ZERO Python,
//! ZERO PyTorch, ZERO NVRTC, ZERO localhost TCP IPC!), taps cleaned 48 kHz microphone audio for
//! outgoing 48 kHz voice-cloned translation, captures Windows 11 Direct App Audio / WASAPI render
//! loopback (denoised by DeepFilterNet3 @ 16 dB) for incoming multi-speaker subtitles, manages
//! 1-click PQC-vault voice reference recording, and plays optional headphone preview / English
//! dub audio with automatic echo-guard suppression.

use std::collections::VecDeque;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use voice_runtime::{
    GpuLoaderConfig, GpuModelLoader, PureRustTranslationRuntime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, RuntimeOutputs, SlangResolver,
};

use crate::audio::{default_device, resolve_app_root_pid, Capture, ComGuard, Dir, Render};
use crate::denoise::{Denoiser, Model, MODEL_RATE};
use crate::dsp::{peak, AtomicF32, StreamResampler};
use crate::engine::{EngineHandle, TranslatorHookCmd};
use crate::pq_crypto::{probe_wav_bytes_duration, PqVoiceVault, PQC_DISPLAY_NAME};
use crate::selection::SelectionWatcher;
use crate::settings::{app_dir, default_voice_ref_path, TranslationSettings};

pub use voice_runtime::SlangNote;

const ASR_RATE: u32 = 16_000;
const ASR_CHUNK_SAMPLES: usize = 160; // 10 ms at 16 kHz (ultra-low-latency direct in-process VAD delivery)
const MAX_SUBTITLES: usize = 80;

/// Languages jointly supported by Qwen3-ASR + HY-MT1.5-1.8B + VoxCPM 2.0 (30-language cloning).
pub const TARGET_LANGUAGES: &[&str] = &[
    "Thai",
    "Japanese",
    "Korean",
    "Chinese",
    "Spanish",
    "French",
    "German",
    "Hindi",
    "Portuguese",
    "Italian",
    "Russian",
    "Arabic",
    "Vietnamese",
    "Indonesian",
    "Malay",
    "Filipino",
    "Tagalog",
    "Turkish",
    "Polish",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Norwegian",
    "Greek",
    "English",
];

pub const SOURCE_LANGUAGES: &[&str] = &[
    "Auto",
    "English",
    "Thai",
    "Japanese",
    "Korean",
    "Chinese",
    "Cantonese",
    "Spanish",
    "French",
    "German",
    "Hindi",
    "Portuguese",
    "Italian",
    "Russian",
    "Arabic",
    "Vietnamese",
    "Indonesian",
    "Malay",
    "Filipino",
    "Tagalog",
    "Turkish",
    "Polish",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Greek",
];

/// Languages natively supported by Cohere Transcribe 2.0 & Nano (14 languages + Auto).
pub const COHERE_LANGUAGES: &[&str] = &[
    "Auto",
    "English",
    "French",
    "German",
    "Italian",
    "Spanish",
    "Portuguese",
    "Greek",
    "Dutch",
    "Polish",
    "Chinese",
    "Japanese",
    "Korean",
    "Vietnamese",
    "Arabic",
];

pub fn is_cohere_quality_mode(mode: &str) -> bool {
    matches!(mode, "cohere_2b" | "cohere_nano")
}

pub fn is_cohere_supported_lang(lang: &str) -> bool {
    COHERE_LANGUAGES
        .iter()
        .any(|&l| l.eq_ignore_ascii_case(lang.trim()))
}

pub fn format_asr_model_label(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() {
        return String::new();
    }
    let low = t.to_ascii_lowercase();
    if low.contains("cohere") && low.contains("nano") {
        "Cohere Transcribe 2.0 Nano".to_string()
    } else if low.contains("cohere") {
        "Cohere Transcribe 2.0 (2B)".to_string()
    } else if low.contains("qwen3-asr-1.7b") {
        "Qwen3-ASR-1.7B".to_string()
    } else if low.contains("qwen3-asr-0.6b") {
        "Qwen3-ASR-0.6B".to_string()
    } else {
        t.to_string()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerState {
    Off,
    Starting,
    Loading,
    Ready,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubDirection {
    Incoming,
    Outgoing,
}

#[derive(Clone, Debug)]
pub struct SubtitleEntry {
    pub id: u64,
    pub direction: SubDirection,
    pub is_final: bool,
    pub speaker_id: u32,
    pub speaker_label: String,
    pub src_lang: String,
    pub tgt_lang: String,
    pub src_text: String,
    pub tgt_text: String,
    pub back_translation: String,
    pub prosody_tag: String,
    pub asr_ms: u32,
    pub mt_ms: u32,
    pub ttfa_ms: u32,
    pub timestamp: String,
    pub slang_notes: Vec<SlangNote>,
    pub updated_at: Instant,
}

#[derive(Clone, Debug)]
pub struct SelectionTranslationEntry {
    pub id: u64,
    pub src_lang: String,
    pub tgt_lang: String,
    pub src_text: String,
    pub tgt_text: String,
    pub back_translation: String,
    pub mt_ms: u32,
    pub timestamp: String,
    pub slang_notes: Vec<SlangNote>,
    pub received_at: Instant,
}

#[derive(Clone, Debug)]
pub struct VoiceProfileInfo {
    pub path: PathBuf,
    pub exists: bool,
    pub duration_s: f32,
    pub recording: bool,
    pub record_progress: f32,
    pub record_level: f32,
    pub status_msg: String,
}

impl Default for VoiceProfileInfo {
    fn default() -> Self {
        let vault = PqVoiceVault::new(&app_dir());
        let (v_exists, v_dur) = vault.probe();
        let (path, exists, duration_s, status_msg) = if v_exists {
            (
                vault.vault_path().to_path_buf(),
                true,
                v_dur,
                format!("Your voice cloned ({v_dur:.1}s) · PQC vault ready"),
            )
        } else {
            let legacy = default_voice_ref_path();
            let (l_exists, l_dur) = probe_wav_duration(&legacy);
            if l_exists {
                (
                    vault.vault_path().to_path_buf(),
                    true,
                    l_dur,
                    format!("Your voice cloned ({l_dur:.1}s) · ready"),
                )
            } else {
                (
                    vault.vault_path().to_path_buf(),
                    false,
                    0.0,
                    "Auto voice clone ready — just turn ON & speak".to_string(),
                )
            }
        };
        Self {
            path,
            exists,
            duration_s,
            recording: false,
            record_progress: 0.0,
            record_level: 0.0,
            status_msg,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TranslatorUiState {
    pub state: WorkerState,
    pub detail: String,
    pub pqc_cipher: String,
    pub vram_mb: u32,
    pub asr_model: String,
    pub mt_model: String,
    pub tts_loaded: bool,
    pub diarizer_loaded: bool,
    pub outgoing_stage: String,
    pub incoming_stage: String,
    pub incoming_error: Option<String>,
    pub subtitles: VecDeque<SubtitleEntry>,
    pub selection: Option<SelectionTranslationEntry>,
    pub profile: VoiceProfileInfo,
}

impl TranslatorUiState {
    /// Human-readable status line including active ASR engine label and VRAM when Ready.
    pub fn status_line(&self) -> String {
        if self.state != WorkerState::Ready {
            return self.detail.clone();
        }
        let mut out = self.detail.clone();
        if !self.asr_model.is_empty() {
            let low = out.to_ascii_lowercase();
            if !low.contains("cohere") && !low.contains("qwen3-asr") {
                if out.is_empty() {
                    out = self.asr_model.clone();
                } else {
                    out.push_str(" · ");
                    out.push_str(&self.asr_model);
                }
            }
        }
        if self.vram_mb > 0 {
            out.push_str(&format!(" · {:.1} GB VRAM", self.vram_mb as f32 / 1024.0));
        }
        out
    }
}

impl Default for TranslatorUiState {
    fn default() -> Self {
        Self {
            state: WorkerState::Off,
            detail: "Off (0 MB VRAM)".to_string(),
            pqc_cipher: String::new(),
            vram_mb: 0,
            asr_model: String::new(),
            mt_model: String::new(),
            tts_loaded: false,
            diarizer_loaded: false,
            outgoing_stage: "idle".to_string(),
            incoming_stage: "idle".to_string(),
            incoming_error: None,
            subtitles: VecDeque::new(),
            selection: None,
            profile: VoiceProfileInfo::default(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Voice Reference WAV Helpers (In-Memory Only — Zero Plaintext Biometric Disk Writes)

pub fn probe_wav_duration(path: &Path) -> (bool, f32) {
    if !path.is_file() {
        return (false, 0.0);
    }
    match hound::WavReader::open(path) {
        Ok(r) => {
            let spec = r.spec();
            let ch = spec.channels.max(1) as f32;
            let sr = spec.sample_rate.max(1) as f32;
            let dur = r.len() as f32 / (ch * sr);
            (dur >= 0.5, dur)
        }
        Err(_) => (false, 0.0),
    }
}

/// Trims leading/trailing silence, checks speech energy, peak-normalizes to -1.5 dBFS,
/// and encodes WAV strictly into an in-memory buffer (zero plaintext biometric audio written to disk).
pub fn finalize_voice_ref_wav_bytes(samples_48k: &[f32]) -> Result<(Vec<u8>, f32)> {
    if samples_48k.len() < MODEL_RATE as usize {
        bail!("Recording too short — speak for at least 3 seconds.");
    }
    // 50 ms sliding RMS to trim dead leading/trailing silence.
    let win = (MODEL_RATE as usize) / 20;
    let mut first = samples_48k.len();
    let mut last = 0usize;
    let mut max_rms = 0.0f32;
    for (idx, chunk) in samples_48k.chunks(win).enumerate() {
        let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len().max(1) as f32).sqrt();
        max_rms = max_rms.max(rms);
        if rms > 0.012 {
            let s = idx * win;
            first = first.min(s);
            last = last.max((s + chunk.len()).min(samples_48k.len()));
        }
    }
    if max_rms < 0.015 || last <= first {
        bail!("Voice too quiet (check mic / mute switch) — speak clearly for 5–8 seconds.");
    }
    let pad = (MODEL_RATE as usize) / 10; // 100 ms breathing room
    let s = first.saturating_sub(pad);
    let e = (last + pad).min(samples_48k.len());
    let mut trimmed = samples_48k[s..e].to_vec();
    let dur = trimmed.len() as f32 / MODEL_RATE as f32;
    if dur < 1.5 {
        bail!("Only {dur:.1}s of speech detected — speak a full sentence (5–8s works best).");
    }
    // Peak normalize to -1.5 dBFS (0.84) for consistent cloning reference loudness.
    let pk = peak(&trimmed).max(1e-5);
    let gain = (0.84 / pk).min(8.0);
    for v in trimmed.iter_mut() {
        *v = (*v * gain).clamp(-0.98, 0.98);
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: MODEL_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cur = Cursor::new(Vec::with_capacity(trimmed.len() * 2 + 64));
    {
        let mut w =
            hound::WavWriter::new(&mut cur, spec).context("encoding voice profile wav in memory")?;
        for &v in &trimmed {
            w.write_sample((v * 32767.0).round() as i16)?;
        }
        w.finalize()?;
    }
    Ok((cur.into_inner(), dur))
}

// ---------------------------------------------------------------------------------------------
// Running In-Process Pure-Rust Session (owned by TranslatorHandle)

#[derive(Clone, Debug, PartialEq, Eq)]
enum LoopbackSource {
    /// Normal Mode: capture a Windows playback device (None = auto-follow Windows Default).
    Device(Option<String>),
    /// Direct App Audio: capture ALL apps EXCEPT Voice.exe (physically zero self-echo!).
    AppAllExcludingSelf,
    /// Direct App Audio: capture ONLY one specific app's process tree (e.g. "Discord.exe").
    AppTree(String),
}

impl LoopbackSource {
    fn from_cfg(cfg: &TranslationSettings) -> Self {
        if cfg.incoming_mode == "app" {
            match cfg.incoming_app.as_deref() {
                Some(exe) if !exe.trim().is_empty() => {
                    LoopbackSource::AppTree(exe.trim().to_string())
                }
                _ => LoopbackSource::AppAllExcludingSelf,
            }
        } else {
            LoopbackSource::Device(cfg.incoming_device.clone())
        }
    }
}

struct RunningSession {
    stop: Arc<AtomicBool>,
    runtime: Arc<PureRustTranslationRuntime>,
    threads: Vec<JoinHandle<()>>,
    /// Dedicated local headphone preview/dub device & ring buffer.
    local_audio_stop: Arc<AtomicBool>,
    local_audio_tx: Arc<Mutex<Option<rtrb::Producer<f32>>>>,
    local_audio_thread: Option<JoinHandle<()>>,
    local_audio_device: Option<String>,
    /// Incoming loopback capture handle (restartable independently when source/mode changes).
    loopback_stop: Arc<AtomicBool>,
    loopback_thread: Option<JoinHandle<()>>,
    loopback_source: LoopbackSource,
    loopback_enabled: bool,
    /// Global highlight-to-translate watcher (mouse drag / double-click / Alt+T hotkey).
    selection_watcher: Option<SelectionWatcher>,
    selection_enabled: bool,
}

impl RunningSession {
    fn shutdown(mut self) {
        if let Some(mut w) = self.selection_watcher.take() {
            w.stop();
        }
        self.stop.store(true, Ordering::Release);
        self.loopback_stop.store(true, Ordering::Release);
        self.local_audio_stop.store(true, Ordering::Release);
        self.runtime.shutdown();
        if let Some(t) = self.loopback_thread.take() {
            let _ = t.join();
        }
        if let Some(t) = self.local_audio_thread.take() {
            let _ = t.join();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Public controller owned by the GUI. When Live Translation is OFF, holds zero threads & 0 MB VRAM.
pub struct TranslatorHandle {
    ui: Arc<Mutex<TranslatorUiState>>,
    pub incoming_peak: Arc<AtomicF32>,
    /// Monotonic epoch ms until which local headphone TTS echo-guard stays active.
    echo_guard_until_ms: Arc<AtomicU64>,
    hear_translated_out: Arc<AtomicBool>,
    hear_myself: Arc<AtomicBool>,
    output_same_as_monitor: Arc<AtomicBool>,
    incoming_dub_enabled: Arc<AtomicBool>,
    mute_raw_while_translating: Arc<AtomicBool>,
    session: Mutex<Option<RunningSession>>,
    /// Active 8-second voice reference recorder thread (runs independently of GPU engine).
    rec_stop: Arc<AtomicBool>,
    rec_thread: Mutex<Option<JoinHandle<()>>>,
    last_cfg: Mutex<Option<TranslationSettings>>,
    monitor_device: Mutex<Option<String>>,
}

fn now_epoch_ms() -> u64 {
    static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();
    MONO_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

impl TranslatorHandle {
    pub fn new() -> Self {
        Self {
            ui: Arc::new(Mutex::new(TranslatorUiState::default())),
            incoming_peak: Arc::new(AtomicF32::new(0.0)),
            echo_guard_until_ms: Arc::new(AtomicU64::new(0)),
            hear_translated_out: Arc::new(AtomicBool::new(false)),
            hear_myself: Arc::new(AtomicBool::new(false)),
            output_same_as_monitor: Arc::new(AtomicBool::new(false)),
            incoming_dub_enabled: Arc::new(AtomicBool::new(false)),
            mute_raw_while_translating: Arc::new(AtomicBool::new(true)),
            session: Mutex::new(None),
            rec_stop: Arc::new(AtomicBool::new(false)),
            rec_thread: Mutex::new(None),
            last_cfg: Mutex::new(None),
            monitor_device: Mutex::new(None),
        }
    }

    pub fn ui_state(&self) -> TranslatorUiState {
        self.ui.lock().unwrap().clone()
    }

    pub fn clear_subtitles(&self) {
        self.ui.lock().unwrap().subtitles.clear();
    }

    pub fn reset_speakers(&self) {
        if let Some(sess) = self.session.lock().unwrap().as_ref() {
            sess.runtime.submit_command(RuntimeCommand::ResetSpeakers);
        }
        self.ui.lock().unwrap().subtitles.clear();
    }

    pub fn lookup_sentence(&self, id: u64) {
        if let Some(sess) = self.session.lock().unwrap().as_ref() {
            sess.runtime
                .submit_command(RuntimeCommand::LookupSentence(id));
        }
    }

    pub fn translate_selection(&self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(sess) = self.session.lock().unwrap().as_ref() {
            sess.runtime
                .submit_command(RuntimeCommand::TranslateSelection {
                    text: trimmed.to_string(),
                });
        }
    }

    pub fn clear_selection(&self) {
        self.ui.lock().unwrap().selection = None;
    }

    pub fn reset_voice_profile(&self) {
        let vault = PqVoiceVault::new(&app_dir());
        vault.clear();
        {
            let mut ui = self.ui.lock().unwrap();
            ui.profile.exists = false;
            ui.profile.duration_s = 0.0;
            ui.profile.path = vault.vault_path().to_path_buf();
            ui.profile.status_msg = "Reset — will auto-clone your next sentence".to_string();
        }
        if let Some(sess) = self.session.lock().unwrap().as_ref() {
            sess.runtime
                .submit_command(RuntimeCommand::ResetVoiceProfile);
        }
    }

    /// Synchronises headphone monitor preference and prevents double-playing outgoing TTS
    /// when Clean Mic's Main output already targets the same speaker/headphone device.
    pub fn set_hear_myself_flag(
        &self,
        hear_myself: bool,
        output_same_as_monitor: bool,
        cfg: &TranslationSettings,
        engine: &EngineHandle,
    ) {
        self.hear_myself.store(hear_myself, Ordering::Relaxed);
        self.output_same_as_monitor
            .store(output_same_as_monitor, Ordering::Relaxed);
        self.hear_translated_out
            .store(cfg.hear_translated_out, Ordering::Relaxed);
        self.mute_raw_while_translating
            .store(cfg.mute_raw_while_translating, Ordering::Relaxed);
        let worker_ready = self.ui.lock().unwrap().state == WorkerState::Ready;
        let outgoing_live = cfg.enabled && cfg.outgoing_enabled;
        engine.controls.translate_mute_raw.store(
            outgoing_live && worker_ready && cfg.mute_raw_while_translating,
            Ordering::Relaxed,
        );
    }

    pub fn set_monitor_device(&self, dev: Option<String>) {
        let mut cur = self.monitor_device.lock().unwrap();
        if *cur != dev {
            *cur = dev.clone();
            drop(cur);
            // If a session is running, restart the local preview/dub render stream on the new device.
            let mut guard = self.session.lock().unwrap();
            if let Some(sess) = guard.as_mut() {
                if sess.local_audio_device != dev {
                    sess.local_audio_stop.store(true, Ordering::Release);
                    if let Some(t) = sess.local_audio_thread.take() {
                        let _ = t.join();
                    }
                    let (stop, tx, thread) = spawn_local_audio_render(
                        dev.clone(),
                        self.echo_guard_until_ms.clone(),
                    );
                    sess.local_audio_stop = stop;
                    *sess.local_audio_tx.lock().unwrap() = Some(tx);
                    sess.local_audio_thread = Some(thread);
                    sess.local_audio_device = dev;
                }
            }
        }
    }

    /// Synchronises engine controls and in-process Pure-Rust GPU runtime lifecycle with `cfg`.
    pub fn apply(&self, cfg: &TranslationSettings, engine: &EngineHandle) {
        self.hear_translated_out
            .store(cfg.hear_translated_out, Ordering::Relaxed);
        self.incoming_dub_enabled
            .store(cfg.incoming_dub_enabled, Ordering::Relaxed);
        self.mute_raw_while_translating
            .store(cfg.mute_raw_while_translating, Ordering::Relaxed);

        let worker_ready = self.ui.lock().unwrap().state == WorkerState::Ready;
        let outgoing_live = cfg.enabled && cfg.outgoing_enabled;
        engine
            .controls
            .translate_outgoing
            .store(outgoing_live, Ordering::Relaxed);
        // Only mute raw mic once the GPU translator is actually Ready so Discord never goes silent during boot!
        engine.controls.translate_mute_raw.store(
            outgoing_live && worker_ready && cfg.mute_raw_while_translating,
            Ordering::Relaxed,
        );

        if !cfg.enabled {
            self.stop_session(engine);
            *self.last_cfg.lock().unwrap() = Some(cfg.clone());
            return;
        }

        let need_start = self.session.lock().unwrap().is_none();
        if need_start {
            if let Err(e) = self.start_session(cfg, engine) {
                log::error!("pure-Rust translator start failed: {e:#}");
                let mut ui = self.ui.lock().unwrap();
                ui.state = WorkerState::Error;
                ui.detail = format!("{e:#}");
            }
        } else {
            // Update running session config & loopback stream if device/enabled changed.
            let mut guard = self.session.lock().unwrap();
            if let Some(sess) = guard.as_mut() {
                let want_lb = cfg.incoming_enabled;
                let want_src = LoopbackSource::from_cfg(cfg);
                if want_lb != sess.loopback_enabled
                    || (want_lb && sess.loopback_source != want_src)
                {
                    sess.loopback_stop.store(true, Ordering::Release);
                    if let Some(t) = sess.loopback_thread.take() {
                        let _ = t.join();
                    }
                    sess.loopback_enabled = want_lb;
                    sess.loopback_source = want_src.clone();
                    if want_lb {
                        let lb_stop = Arc::new(AtomicBool::new(false));
                        let lb_thread = spawn_incoming_loopback(
                            want_src,
                            Arc::clone(&sess.runtime),
                            self.incoming_peak.clone(),
                            self.echo_guard_until_ms.clone(),
                            self.ui.clone(),
                            lb_stop.clone(),
                        );
                        sess.loopback_stop = lb_stop;
                        sess.loopback_thread = Some(lb_thread);
                    }
                }
                if cfg.selection_translate_enabled != sess.selection_enabled {
                    if let Some(mut w) = sess.selection_watcher.take() {
                        w.stop();
                    }
                    sess.selection_enabled = cfg.selection_translate_enabled;
                    if cfg.selection_translate_enabled {
                        let rt = Arc::clone(&sess.runtime);
                        sess.selection_watcher = Some(SelectionWatcher::start(move |text| {
                            rt.submit_command(RuntimeCommand::TranslateSelection { text });
                        }));
                    }
                }
                let was_clone_enabled = self
                    .last_cfg
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|c| c.voice_clone_enabled);
                sess.runtime
                    .submit_command(RuntimeCommand::Config(make_runtime_config(cfg)));
                if cfg.voice_clone_enabled && !was_clone_enabled {
                    let vault = PqVoiceVault::new(&app_dir());
                    match vault.unseal_bytes() {
                        Ok(Some((wav_bytes, dur))) => {
                            sess.runtime
                                .submit_command(RuntimeCommand::SetRefBytes(wav_bytes));
                            let mut ui = self.ui.lock().unwrap();
                            ui.profile.exists = true;
                            ui.profile.path = vault.vault_path().to_path_buf();
                            if dur > 0.0 {
                                ui.profile.duration_s = dur;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => log::warn!("PQC voice vault unseal on toggle skipped: {e:#}"),
                    }
                }
            }
        }
        *self.last_cfg.lock().unwrap() = Some(cfg.clone());
    }

    pub fn trigger_test_clone(&self, target_lang: &str) {
        let guard = self.session.lock().unwrap();
        if let Some(sess) = guard.as_ref() {
            let sample = match target_lang {
                "Thai" => "Hello! This is my cloned voice speaking Thai in real time.",
                "Japanese" => "Hello! This is my cloned voice speaking Japanese in real time.",
                "Korean" => "Hello! This is my cloned voice speaking Korean in real time.",
                "Chinese" => "Hello! This is my cloned voice speaking Chinese in real time.",
                "Spanish" => "Hello! This is my cloned voice speaking Spanish in real time.",
                "Filipino" | "Tagalog" => {
                    "Hello! This is my cloned voice speaking Filipino in real time."
                }
                _ => "Hello! This is my cloned voice speaking live.",
            };
            sess.runtime.submit_command(RuntimeCommand::TestClone {
                text: sample.to_string(),
                target_lang: target_lang.to_string(),
            });
        } else {
            let mut ui = self.ui.lock().unwrap();
            ui.profile.status_msg =
                "Turn Live Translation ON first to test voice clone.".to_string();
        }
    }

    pub fn import_voice_ref(&self, src: &Path) {
        const MAX_WAV_BYTES: u64 = 30 * 1024 * 1024;
        if let Ok(meta) = std::fs::metadata(src) {
            if meta.len() > MAX_WAV_BYTES {
                self.ui.lock().unwrap().profile.status_msg =
                    "Import failed: WAV file is larger than 30 MB.".to_string();
                return;
            }
        }
        let vault = PqVoiceVault::new(&app_dir());
        match std::fs::read(src) {
            Ok(raw) => {
                // Strictly validate WAV container, sample rate, and duration BEFORE touching the PQC vault!
                let dur = match hound::WavReader::new(Cursor::new(&raw)) {
                    Ok(reader) => {
                        let spec = reader.spec();
                        if spec.channels == 0 || spec.sample_rate < 8_000 {
                            self.ui.lock().unwrap().profile.status_msg =
                                "Import failed: invalid WAV sample rate or channel count."
                                    .to_string();
                            return;
                        }
                        let secs = reader.duration() as f32 / spec.sample_rate as f32;
                        if !secs.is_finite() || secs < 0.5 || secs > 30.0 {
                            self.ui.lock().unwrap().profile.status_msg = format!(
                                "Import failed: voice sample must be 0.5s–30s (got {secs:.1}s)."
                            );
                            return;
                        }
                        secs
                    }
                    Err(_) => {
                        self.ui.lock().unwrap().profile.status_msg =
                            "Import failed: please drop a valid .wav audio file (0.5s–30s)."
                                .to_string();
                        return;
                    }
                };
                if let Err(e) = vault.seal_bytes(&raw, dur) {
                    self.ui.lock().unwrap().profile.status_msg =
                        format!("PQC vault encrypt failed: {e:#}");
                    return;
                }
                {
                    let mut ui = self.ui.lock().unwrap();
                    ui.profile.path = vault.vault_path().to_path_buf();
                    ui.profile.exists = true;
                    ui.profile.duration_s = dur;
                    ui.profile.status_msg =
                        format!("Imported voice ({dur:.1}s) · PQC vault encrypted");
                }
                if let Some(sess) = self.session.lock().unwrap().as_ref() {
                    sess.runtime
                        .submit_command(RuntimeCommand::SetRefBytes(raw));
                }
            }
            Err(e) => {
                self.ui.lock().unwrap().profile.status_msg = format!("Import failed: {e}");
            }
        }
    }

    pub fn start_record_voice_ref(&self, engine: &EngineHandle) {
        if self.ui.lock().unwrap().profile.recording {
            return;
        }
        // Clean up any previous finished recorder thread.
        if let Some(t) = self.rec_thread.lock().unwrap().take() {
            let _ = t.join();
        }
        let (prod, mut cons) = rtrb::RingBuffer::<f32>::new(MODEL_RATE as usize * 2);
        engine.send_translator_hook(TranslatorHookCmd::SetRecTap(Some(prod)));
        engine
            .controls
            .recording_voice_ref
            .store(true, Ordering::Release);

        self.rec_stop.store(false, Ordering::Release);
        {
            let mut ui = self.ui.lock().unwrap();
            ui.profile.recording = true;
            ui.profile.record_progress = 0.0;
            ui.profile.record_level = 0.0;
            ui.profile.status_msg =
                "Recording clean voice (speak naturally for 8s)...".to_string();
        }

        let stop = self.rec_stop.clone();
        let ui = self.ui.clone();
        let controls = engine.controls.clone();
        let session_rt = self
            .session
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| Arc::clone(&s.runtime));

        let handle = thread::Builder::new()
            .name("voice-ref-rec".into())
            .spawn(move || {
                let max_samples = MODEL_RATE as usize * 8; // 8 seconds
                let mut recorded = Vec::with_capacity(max_samples);
                let started = Instant::now();
                while !stop.load(Ordering::Acquire) && recorded.len() < max_samples {
                    let avail = cons.slots();
                    if avail > 0 {
                        let take = avail.min(max_samples - recorded.len());
                        if let Ok(chunk) = cons.read_chunk(take) {
                            let (a, b) = chunk.as_slices();
                            let pk = peak(a).max(peak(b));
                            recorded.extend_from_slice(a);
                            recorded.extend_from_slice(b);
                            chunk.commit_all();
                            let mut st = ui.lock().unwrap();
                            st.profile.record_progress =
                                (recorded.len() as f32 / max_samples as f32).clamp(0.0, 1.0);
                            st.profile.record_level = pk;
                        }
                    } else {
                        if started.elapsed() > Duration::from_secs(12) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(15));
                    }
                }
                controls
                    .recording_voice_ref
                    .store(false, Ordering::Release);

                let vault = PqVoiceVault::new(&app_dir());
                match finalize_voice_ref_wav_bytes(&recorded).and_then(|(wav_bytes, dur)| {
                    vault.seal_bytes(&wav_bytes, dur)?;
                    Ok((wav_bytes, dur))
                }) {
                    Ok((wav_bytes, dur)) => {
                        {
                            let mut st = ui.lock().unwrap();
                            st.profile.recording = false;
                            st.profile.record_progress = 1.0;
                            st.profile.exists = true;
                            st.profile.duration_s = dur;
                            st.profile.path = vault.vault_path().to_path_buf();
                            st.profile.status_msg =
                                format!("Voice profile saved ({dur:.1}s) · PQC vault ready");
                        }
                        if let Some(rt) = session_rt {
                            rt.submit_command(RuntimeCommand::SetRefBytes(wav_bytes));
                        }
                    }
                    Err(e) => {
                        let mut st = ui.lock().unwrap();
                        st.profile.recording = false;
                        st.profile.record_progress = 0.0;
                        st.profile.status_msg = format!("{e:#}");
                    }
                }
            })
            .expect("spawn ref recorder");
        *self.rec_thread.lock().unwrap() = Some(handle);
    }

    pub fn stop_record_voice_ref(&self) {
        self.rec_stop.store(true, Ordering::Release);
    }

    fn start_session(&self, cfg: &TranslationSettings, engine: &EngineHandle) -> Result<()> {
        {
            let mut ui = self.ui.lock().unwrap();
            ui.state = WorkerState::Loading;
            ui.detail = "Starting Pure-Rust CUDA translation engine...".to_string();
            ui.pqc_cipher = PQC_DISPLAY_NAME.to_string();
            ui.incoming_error = None;
        }

        // Spin up 100% pure-Rust in-process GPU runtime (ZERO Python, ZERO TCP, ZERO NVRTC!).
        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let slang = Arc::new(SlangResolver::new(Some(app_dir().join("slang_cache.json"))));
        slang.set_web_lookup_enabled(cfg.slang_lookup_enabled);
        let loader = Box::new(GpuModelLoader::new(GpuLoaderConfig::default()));
        let rt_cfg = make_runtime_config(cfg);
        let runtime = PureRustTranslationRuntime::start_with_loader(rt_cfg, loader, slang, outputs)
            .map_err(|e| anyhow!("{e}"))?;

        log::info!(
            "Started 100% Pure-Rust in-process GPU translation runtime (Voice Vault: {PQC_DISPLAY_NAME})"
        );

        // Unseal PQC biometric voice profile strictly in RAM (zero plaintext WAV on disk!).
        if cfg.voice_clone_enabled {
            let vault = PqVoiceVault::new(&app_dir());
            match vault.unseal_bytes() {
                Ok(Some((wav_bytes, dur))) => {
                    runtime.submit_command(RuntimeCommand::SetRefBytes(wav_bytes));
                    let mut st = self.ui.lock().unwrap();
                    st.profile.exists = true;
                    st.profile.path = vault.vault_path().to_path_buf();
                    if dur > 0.0 {
                        st.profile.duration_s = dur;
                    }
                }
                Ok(None) => {}
                Err(e) => log::warn!("PQC voice vault unseal skipped: {e:#}"),
            }
        }

        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();

        // Attach outgoing mic tap + TTS playback ring buffers to the Pro Audio engine.
        let (mic_prod, mic_cons) = rtrb::RingBuffer::<f32>::new(MODEL_RATE as usize * 2);
        let (tts_prod, tts_cons) = rtrb::RingBuffer::<f32>::new(MODEL_RATE as usize * 20); // 20s streaming buffer
        engine.send_translator_hook(TranslatorHookCmd::SetMicTap(Some(mic_prod)));
        engine.send_translator_hook(TranslatorHookCmd::SetTtsPlay(Some(tts_cons)));

        // Local headphone preview / incoming English dub playback render thread.
        let mon_dev = self.monitor_device.lock().unwrap().clone();
        let (local_stop, local_tx, local_thread) =
            spawn_local_audio_render(mon_dev.clone(), self.echo_guard_until_ms.clone());
        let local_tx_shared = Arc::new(Mutex::new(Some(local_tx)));

        // 1. Outgoing mic pump thread: 48 kHz -> 16 kHz -> direct in-process `runtime.push_f32(0, ...)`.
        {
            let stop = stop.clone();
            let rt = Arc::clone(&runtime);
            let controls = engine.controls.clone();
            let echo_guard = self.echo_guard_until_ms.clone();
            let engine_reattach_tx = engine.clone_hook_sender();
            threads.push(
                thread::Builder::new()
                    .name("translator-mic-tx".into())
                    .spawn(move || {
                        let mut cons = mic_cons;
                        let mut rs = match StreamResampler::new(MODEL_RATE, ASR_RATE, 480, 1.001) {
                            Ok(r) => r,
                            Err(e) => {
                                log::error!("mic resampler: {e}");
                                return;
                            }
                        };
                        let mut buf48 = Vec::with_capacity(4800);
                        let mut buf16 = Vec::with_capacity(1600);
                        let silent_chunk = [0.0f32; ASR_CHUNK_SAMPLES];
                        while !stop.load(Ordering::Acquire) {
                            if cons.is_abandoned() {
                                // Engine restarted mic (e.g. user changed microphone) -> re-attach seamlessly!
                                let (p, c) =
                                    rtrb::RingBuffer::<f32>::new(MODEL_RATE as usize * 2);
                                engine_reattach_tx(TranslatorHookCmd::SetMicTap(Some(p)));
                                cons = c;
                                thread::sleep(Duration::from_millis(50));
                                continue;
                            }
                            let avail = cons.slots();
                            if avail >= 480 {
                                buf48.clear();
                                let take = avail.min(4800);
                                if let Ok(chunk) = cons.read_chunk(take) {
                                    let (a, b) = chunk.as_slices();
                                    buf48.extend_from_slice(a);
                                    buf48.extend_from_slice(b);
                                    chunk.commit_all();
                                }
                                rs.process(&buf48, &mut buf16);
                                // Gate mic input while Voice's own local headphone preview is speaking
                                // so headset speaker bleed never causes a self-translation feedback loop!
                                let guarded = now_epoch_ms() < echo_guard.load(Ordering::Relaxed);
                                let mut pos = 0;
                                while buf16.len() - pos >= ASR_CHUNK_SAMPLES {
                                    if controls.translate_outgoing.load(Ordering::Relaxed) {
                                        if guarded {
                                            rt.push_f32(0, &silent_chunk);
                                        } else {
                                            rt.push_f32(0, &buf16[pos..pos + ASR_CHUNK_SAMPLES]);
                                        }
                                    }
                                    pos += ASR_CHUNK_SAMPLES;
                                }
                                if pos > 0 {
                                    buf16.drain(..pos);
                                }
                            } else {
                                thread::sleep(Duration::from_millis(2));
                            }
                        }
                    })
                    .expect("spawn mic-tx thread"),
            );
        }

        // 2. Runtime events thread: receives status/VAD/subtitle/ref_ready events directly in-process.
        {
            let stop = stop.clone();
            let ui = self.ui.clone();
            let controls = engine.controls.clone();
            let mute_raw_pref = self.mute_raw_while_translating.clone();
            let events_rx = rxs.events;
            threads.push(
                thread::Builder::new()
                    .name("translator-events".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            match events_rx.recv_timeout(Duration::from_millis(50)) {
                                Ok(ev) => {
                                    let status_transition = match &ev {
                                        RuntimeEvent::Status { state, .. } if state == "ready" => {
                                            Some(true)
                                        }
                                        RuntimeEvent::Status { state, .. }
                                            if state == "loading" || state == "error" =>
                                        {
                                            Some(false)
                                        }
                                        _ => None,
                                    };
                                    apply_runtime_event(&ui, ev);
                                    if let Some(is_ready) = status_transition {
                                        let outgoing_live =
                                            controls.translate_outgoing.load(Ordering::Relaxed);
                                        controls.translate_mute_raw.store(
                                            is_ready
                                                && outgoing_live
                                                && mute_raw_pref.load(Ordering::Relaxed),
                                            Ordering::Relaxed,
                                        );
                                    }
                                }
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    })
                    .expect("spawn translator-events thread"),
            );
        }

        // 3. Streamed 48 kHz TTS audio router thread: ch 0 -> VB-CABLE + optional monitor, ch 1/2 -> headphones.
        {
            let stop = stop.clone();
            let hear_out = self.hear_translated_out.clone();
            let hear_myself = self.hear_myself.clone();
            let same_out_mon = self.output_same_as_monitor.clone();
            let inc_dub = self.incoming_dub_enabled.clone();
            let local_tx_shared = local_tx_shared.clone();
            let engine_reattach_tx = engine.clone_hook_sender();
            let audio_rx = rxs.audio_out;
            threads.push(
                thread::Builder::new()
                    .name("translator-audio".into())
                    .spawn(move || {
                        let mut tts_prod = tts_prod;
                        while !stop.load(Ordering::Acquire) {
                            match audio_rx.recv_timeout(Duration::from_millis(25)) {
                                Ok(chunk) => {
                                    let samples = &chunk.samples_48k;
                                    if chunk.channel == 0 {
                                        // Outgoing cloned voice -> Main output (VB-CABLE / Speakers) via Pro Audio ring!
                                        if tts_prod.is_abandoned() {
                                            let (p, c) = rtrb::RingBuffer::<f32>::new(
                                                MODEL_RATE as usize * 20,
                                            );
                                            engine_reattach_tx(TranslatorHookCmd::SetTtsPlay(
                                                Some(c),
                                            ));
                                            tts_prod = p;
                                        }
                                        push_ring_nonblocking(&mut tts_prod, samples);
                                        // Only mirror to local headphone preview if Main output is a DIFFERENT
                                        // device (e.g. VB-CABLE); prevents double playback / flanging when Main is Speakers!
                                        if (hear_out.load(Ordering::Relaxed)
                                            || hear_myself.load(Ordering::Relaxed))
                                            && !same_out_mon.load(Ordering::Relaxed)
                                        {
                                            if let Ok(mut g) = local_tx_shared.lock() {
                                                if let Some(lp) = g.as_mut() {
                                                    push_ring_nonblocking(lp, samples);
                                                }
                                            }
                                        }
                                    } else if chunk.channel == 1 || chunk.channel == 2 {
                                        // ch 1 = Incoming English dub (if enabled), ch 2 = Test Clone preview (always play!)
                                        if chunk.channel == 2 || inc_dub.load(Ordering::Relaxed) {
                                            if let Ok(mut g) = local_tx_shared.lock() {
                                                if let Some(lp) = g.as_mut() {
                                                    push_ring_nonblocking(lp, samples);
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    })
                    .expect("spawn translator-audio thread"),
            );
        }

        // 4. Auto voice-clone biometric vault sealer thread (strictly in-RAM -> PQC Vault, zero plaintext WAV!).
        {
            let stop = stop.clone();
            let ui = self.ui.clone();
            let vref_rx = rxs.voice_ref_bytes;
            threads.push(
                thread::Builder::new()
                    .name("translator-vref".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            match vref_rx.recv_timeout(Duration::from_millis(100)) {
                                Ok(wav_bytes) => {
                                    let dur = probe_wav_bytes_duration(&wav_bytes).unwrap_or(0.0);
                                    let vault = PqVoiceVault::new(&app_dir());
                                    match vault.seal_bytes(&wav_bytes, dur) {
                                        Ok(()) => {
                                            log::info!(
                                                "Sealed auto-cloned voice ({dur:.1}s) into PQC vault ({PQC_DISPLAY_NAME})"
                                            );
                                            let mut st = ui.lock().unwrap();
                                            st.profile.exists = true;
                                            st.profile.path = vault.vault_path().to_path_buf();
                                            if dur > 0.0 {
                                                st.profile.duration_s = dur;
                                            }
                                        }
                                        Err(e) => log::warn!("PQC voice vault seal failed: {e:#}"),
                                    }
                                }
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    })
                    .expect("spawn translator-vref thread"),
            );
        }

        // 5. Incoming loopback capture thread (only if incoming_enabled is ON).
        let lb_source = LoopbackSource::from_cfg(cfg);
        let (lb_stop, lb_thread) = if cfg.incoming_enabled {
            let s = Arc::new(AtomicBool::new(false));
            let t = spawn_incoming_loopback(
                lb_source.clone(),
                Arc::clone(&runtime),
                self.incoming_peak.clone(),
                self.echo_guard_until_ms.clone(),
                self.ui.clone(),
                s.clone(),
            );
            (s, Some(t))
        } else {
            (Arc::new(AtomicBool::new(true)), None)
        };

        // 6. Global highlight-to-translate watcher (mouse drag / multi-click / Alt+T)
        let selection_watcher = if cfg.selection_translate_enabled {
            let rt = Arc::clone(&runtime);
            Some(SelectionWatcher::start(move |text| {
                rt.submit_command(RuntimeCommand::TranslateSelection { text });
            }))
        } else {
            None
        };

        *self.session.lock().unwrap() = Some(RunningSession {
            stop,
            runtime,
            threads,
            local_audio_stop: local_stop,
            local_audio_tx: local_tx_shared,
            local_audio_thread: Some(local_thread),
            local_audio_device: mon_dev,
            loopback_stop: lb_stop,
            loopback_thread: lb_thread,
            loopback_source: lb_source,
            loopback_enabled: cfg.incoming_enabled,
            selection_watcher,
            selection_enabled: cfg.selection_translate_enabled,
        });
        Ok(())
    }

    fn stop_session(&self, engine: &EngineHandle) {
        engine
            .controls
            .translate_outgoing
            .store(false, Ordering::Relaxed);
        engine
            .controls
            .translate_mute_raw
            .store(false, Ordering::Relaxed);
        engine.send_translator_hook(TranslatorHookCmd::SetMicTap(None));
        engine.send_translator_hook(TranslatorHookCmd::SetTtsPlay(None));
        if let Some(sess) = self.session.lock().unwrap().take() {
            sess.shutdown();
        }
        let mut ui = self.ui.lock().unwrap();
        ui.state = WorkerState::Off;
        ui.detail = "Off (0 MB VRAM)".to_string();
        ui.pqc_cipher.clear();
        ui.vram_mb = 0;
        ui.asr_model.clear();
        ui.mt_model.clear();
        ui.tts_loaded = false;
        ui.diarizer_loaded = false;
        ui.outgoing_stage = "idle".to_string();
        ui.incoming_stage = "idle".to_string();
        ui.incoming_error = None;
        ui.selection = None;
    }

    pub fn shutdown(&self, engine: &EngineHandle) {
        self.rec_stop.store(true, Ordering::Release);
        engine
            .controls
            .recording_voice_ref
            .store(false, Ordering::Release);
        if let Some(t) = self.rec_thread.lock().unwrap().take() {
            let _ = t.join();
        }
        self.stop_session(engine);
    }
}

fn push_ring_nonblocking(prod: &mut rtrb::Producer<f32>, samples: &[f32]) {
    let mut offset = 0;
    while offset < samples.len() {
        let slots = prod.slots();
        if slots == 0 {
            break;
        }
        let n = slots.min(samples.len() - offset);
        if let Ok(chunk) = prod.write_chunk_uninit(n) {
            chunk.fill_from_iter(samples[offset..offset + n].iter().copied());
        }
        offset += n;
    }
}

fn make_runtime_config(cfg: &TranslationSettings) -> RuntimeConfig {
    RuntimeConfig {
        outgoing_enabled: cfg.outgoing_enabled,
        incoming_enabled: cfg.incoming_enabled,
        source_lang: cfg.source_lang.clone(),
        target_lang: cfg.target_lang.clone(),
        incoming_lang: cfg.incoming_lang.clone(),
        incoming_dub: cfg.incoming_dub_enabled,
        voice_clone_enabled: cfg.voice_clone_enabled,
        multi_speaker_enabled: cfg.multi_speaker_enabled,
        slang_lookup_enabled: cfg.slang_lookup_enabled,
        back_translate_enabled: cfg.back_translate_enabled,
        emotion_transfer_enabled: cfg.emotion_transfer_enabled,
        ref_wav: String::new(),
        quality_mode: cfg.quality_mode.clone(),
        transcript_mode: cfg.transcript_mode.clone(),
        vad_silence_ms: cfg.vad_silence_ms,
        tts_steps: cfg.tts_steps,
    }
}

fn apply_runtime_event(ui: &Arc<Mutex<TranslatorUiState>>, ev: RuntimeEvent) {
    let mut st = ui.lock().unwrap();
    match ev {
        RuntimeEvent::Status {
            state,
            detail,
            vram_mb,
            asr_model,
            mt_model,
            tts_loaded,
            diarizer_loaded,
        } => {
            st.state = match state.as_str() {
                "ready" => WorkerState::Ready,
                "loading" => WorkerState::Loading,
                "error" => WorkerState::Error,
                _ => WorkerState::Starting,
            };
            st.detail = detail;
            if vram_mb > 0 {
                st.vram_mb = vram_mb;
            }
            if !asr_model.is_empty() {
                st.asr_model = format_asr_model_label(&asr_model);
            }
            if !mt_model.is_empty() {
                st.mt_model = mt_model;
            }
            st.tts_loaded = tts_loaded;
            st.diarizer_loaded = diarizer_loaded;
            match state.as_str() {
                "ready" => log::info!("translator Ready: {} ({} MB VRAM)", st.detail, st.vram_mb),
                "loading" => log::info!("translator Loading: {}", st.detail),
                "error" => log::error!("translator Error: {}", st.detail),
                _ => {}
            }
        }
        RuntimeEvent::Vad { channel, stage } => {
            if channel == 0 {
                st.outgoing_stage = stage;
            } else {
                st.incoming_stage = stage;
            }
        }
        RuntimeEvent::Subtitle {
            id,
            direction,
            is_final,
            speaker_id,
            speaker_label,
            src_lang,
            tgt_lang,
            src_text,
            tgt_text,
            back_translation,
            prosody_tag,
            asr_ms,
            mt_ms,
            ttfa_ms,
            timestamp,
            slang_notes,
            spec_hit: _,
        } => {
            let dir = if direction == "outgoing" {
                SubDirection::Outgoing
            } else {
                SubDirection::Incoming
            };
            let label = if !speaker_label.is_empty() {
                speaker_label
            } else if dir == SubDirection::Outgoing {
                "You".to_string()
            } else {
                format!("Speaker {}", speaker_id.max(1))
            };
            let has_bt = !back_translation.is_empty();
            if is_final {
                if has_bt {
                    log::info!("[check] [{label}] {tgt_lang}->English: {back_translation}");
                } else {
                    log::info!("[sub] [{label}] {src_lang}->{tgt_lang}: {tgt_text}");
                    if dir == SubDirection::Outgoing && ttfa_ms == 0 && !prosody_tag.is_empty() {
                        log::info!("[prosody] [{label}] tone={prosody_tag} ({src_lang}->{tgt_lang}): {src_text}");
                    }
                }
                if !slang_notes.is_empty() {
                    let summary = slang_notes
                        .iter()
                        .map(|n| format!("{}={} ({})", n.term, n.meaning, n.source))
                        .collect::<Vec<_>>()
                        .join(" | ");
                    log::info!("[slang] [{label}] {summary}");
                }
            }
            if let Some(existing) = st
                .subtitles
                .iter_mut()
                .rev()
                .find(|e| e.id == id && e.direction == dir)
            {
                let merged_bt = if !back_translation.is_empty() {
                    back_translation
                } else {
                    std::mem::take(&mut existing.back_translation)
                };
                let merged_prosody = if !prosody_tag.is_empty() {
                    prosody_tag
                } else {
                    std::mem::take(&mut existing.prosody_tag)
                };
                let merged_ttfa = if ttfa_ms > 0 {
                    ttfa_ms
                } else {
                    existing.ttfa_ms
                };
                let merged_slang = if !slang_notes.is_empty() {
                    slang_notes
                } else {
                    std::mem::take(&mut existing.slang_notes)
                };
                *existing = SubtitleEntry {
                    id,
                    direction: dir,
                    is_final,
                    speaker_id,
                    speaker_label: label,
                    src_lang,
                    tgt_lang,
                    src_text,
                    tgt_text,
                    back_translation: merged_bt,
                    prosody_tag: merged_prosody,
                    asr_ms,
                    mt_ms,
                    ttfa_ms: merged_ttfa,
                    timestamp,
                    slang_notes: merged_slang,
                    updated_at: Instant::now(),
                };
            } else {
                st.subtitles.push_back(SubtitleEntry {
                    id,
                    direction: dir,
                    is_final,
                    speaker_id,
                    speaker_label: label,
                    src_lang,
                    tgt_lang,
                    src_text,
                    tgt_text,
                    back_translation,
                    prosody_tag,
                    asr_ms,
                    mt_ms,
                    ttfa_ms,
                    timestamp,
                    slang_notes,
                    updated_at: Instant::now(),
                });
                while st.subtitles.len() > MAX_SUBTITLES {
                    st.subtitles.pop_front();
                }
            }
        }
        RuntimeEvent::SelectionTranslation {
            id,
            src_lang,
            tgt_lang,
            src_text,
            tgt_text,
            back_translation,
            mt_ms,
            timestamp,
            slang_notes,
        } => {
            log::info!("[sel] {src_lang}->{tgt_lang} ({mt_ms} ms): {tgt_text}");
            if !back_translation.is_empty() {
                log::info!("[sel-check] {tgt_lang}->English: {back_translation}");
            }
            st.selection = Some(SelectionTranslationEntry {
                id,
                src_lang,
                tgt_lang,
                src_text,
                tgt_text,
                back_translation,
                mt_ms,
                timestamp,
                slang_notes,
                received_at: Instant::now(),
            });
        }
        RuntimeEvent::RefReady { ok, detail } => {
            if !detail.is_empty() {
                log::info!("voice clone ref: {detail} (ok={ok})");
                st.profile.status_msg = detail;
            }
            if ok {
                let vault = PqVoiceVault::new(&app_dir());
                let (exists, dur) = vault.probe();
                if exists {
                    st.profile.exists = true;
                    st.profile.path = vault.vault_path().to_path_buf();
                    if dur > 0.0 {
                        st.profile.duration_s = dur;
                    }
                }
            }
        }
    }
}

/// Captures incoming audio via EITHER Windows 11 native Per-App Process Loopback
/// (zero self-echo & per-app isolation!) OR Normal Mode WASAPI render device loopback,
/// denoises with 48 kHz DeepFilterNet3 @ 16 dB on CPU, and feeds 16 kHz `f32` directly into
/// `PureRustTranslationRuntime` channel 1 (zero TCP / zero PCM16 conversion).
fn spawn_incoming_loopback(
    source: LoopbackSource,
    runtime: Arc<PureRustTranslationRuntime>,
    peak_meter: Arc<AtomicF32>,
    echo_guard_until_ms: Arc<AtomicU64>,
    ui: Arc<Mutex<TranslatorUiState>>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("translator-loopback".into())
        .spawn(move || {
            let _com = ComGuard::new();
            while !stop.load(Ordering::Acquire) {
                match run_loopback_once(
                    &source,
                    &runtime,
                    &peak_meter,
                    &echo_guard_until_ms,
                    &ui,
                    &stop,
                ) {
                    Ok(true) => {
                        // Windows default output or target app PID changed — reopen cleanly!
                        thread::sleep(Duration::from_millis(80));
                        continue;
                    }
                    Ok(false) => break,
                    Err(e) => {
                        log::warn!("incoming loopback: {e:#}");
                        ui.lock().unwrap().incoming_error = Some(format!("{e:#}"));
                        for _ in 0..15 {
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }
            }
            ui.lock().unwrap().incoming_error = None;
        })
        .expect("spawn loopback thread")
}

fn run_loopback_once(
    source: &LoopbackSource,
    runtime: &PureRustTranslationRuntime,
    peak_meter: &Arc<AtomicF32>,
    echo_guard_until_ms: &Arc<AtomicU64>,
    ui: &Arc<Mutex<TranslatorUiState>>,
    stop: &AtomicBool,
) -> Result<bool> {
    let mut tracked_app_pid: Option<u32> = None;
    let is_process_loopback = !matches!(source, LoopbackSource::Device(_));
    let follow_default = matches!(source, LoopbackSource::Device(None));

    let mut cap = match source {
        LoopbackSource::Device(dev) => {
            // Poll mode (event=false) works reliably on WASAPI loopback even when output is quiet.
            Capture::open(dev.as_deref(), true, false)?
        }
        LoopbackSource::AppAllExcludingSelf => {
            let my_pid = std::process::id();
            Capture::open_process_loopback(my_pid, false, "All Apps (excl. Voice · Zero Echo)")?
        }
        LoopbackSource::AppTree(exe) => {
            let Some(pid) = resolve_app_root_pid(exe) else {
                ui.lock().unwrap().incoming_error =
                    Some(format!("Waiting for {exe} to open..."));
                for _ in 0..10 {
                    if stop.load(Ordering::Acquire) {
                        return Ok(false);
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                return Ok(true);
            };
            tracked_app_pid = Some(pid);
            Capture::open_process_loopback(pid, true, &format!("App: {exe} (PID {pid})"))?
        }
    };

    let rate = cap.format.rate;
    let ch = cap.format.channels.max(1);

    // Studio-grade 48 kHz AI Noise Suppression (DeepFilterNet3 LowLatency, CPU, 0 MB VRAM)
    // right on the incoming loopback copy! Strips callers' PC fans, AC hum, mechanical keyboards,
    // and room noise BEFORE Silero VAD, CAM++, Nemotron-3, and Cohere/Qwen3-ASR ever see it.
    let mut denoiser = match Denoiser::new(Model::LowLatency, 0.02) {
        Ok(mut d) => {
            d.set_atten_db(16.0);
            let zeros = vec![0.0f32; d.hop_size()];
            let mut scratch = vec![0.0f32; d.hop_size()];
            for _ in 0..4 {
                d.process(&zeros, &mut scratch);
            }
            Some(d)
        }
        Err(e) => {
            log::warn!("incoming loopback denoiser unavailable (continuing raw): {e:#}");
            None
        }
    };
    let mut rs_to_48 = if rate != MODEL_RATE {
        Some(StreamResampler::new(
            rate,
            MODEL_RATE,
            (rate / 100).max(160) as usize,
            1.001,
        )?)
    } else {
        None
    };
    let mut rs_to_16 = StreamResampler::new(MODEL_RATE, ASR_RATE, 480, 1.001)?;

    cap.start()?;
    ui.lock().unwrap().incoming_error = None;
    log::info!(
        "incoming loopback '{}': {} Hz, {} ch (DeepFilterNet3 AI denoise: {})",
        cap.device.name,
        rate,
        ch,
        if denoiser.is_some() {
            "ON @ 16 dB"
        } else {
            "OFF"
        }
    );

    let mut inter = Vec::with_capacity(rate as usize * ch / 5);
    let mut mono = Vec::with_capacity(rate as usize / 5);
    let mut buf48 = Vec::with_capacity(MODEL_RATE as usize / 5);
    let mut clean48 = Vec::with_capacity(MODEL_RATE as usize / 5);
    let mut hop_out = [0.0f32; 480];
    let mut buf16 = Vec::with_capacity(1600);
    let silent_frame = [0.0f32; ASR_CHUNK_SAMPLES];
    let mut last_packet = Instant::now();
    let mut last_watch_check = Instant::now();
    let mut silent_hops: u32 = 100;

    while !stop.load(Ordering::Acquire) {
        if follow_default && last_watch_check.elapsed() >= Duration::from_millis(750) {
            last_watch_check = Instant::now();
            if let Ok(Some(cur_def)) = default_device(Dir::Render) {
                if cur_def.id != cap.device.id {
                    log::info!(
                        "Windows default output changed; moving incoming loopback '{}' -> '{}'",
                        cap.device.name,
                        cur_def.name
                    );
                    return Ok(true);
                }
            }
        } else if let (LoopbackSource::AppTree(exe), Some(cur_pid)) = (source, tracked_app_pid) {
            if last_watch_check.elapsed() >= Duration::from_millis(1500) {
                last_watch_check = Instant::now();
                let new_pid = resolve_app_root_pid(exe);
                if new_pid != Some(cur_pid) {
                    log::info!(
                        "Target app '{}' process tree changed ({:?} -> {:?}); reattaching loopback",
                        exe,
                        Some(cur_pid),
                        new_pid
                    );
                    return Ok(true);
                }
            }
        }
        inter.clear();
        let info = cap.read(&mut inter)?;
        if info.frames > 0 {
            last_packet = Instant::now();
            mono.clear();
            // Mix front-left/front-right stereo channels only so 5.1/7.1 headsets don't lose -12 dB.
            let mix_ch = ch.min(2).max(1);
            let inv = 1.0 / mix_ch as f32;
            for f in inter.chunks_exact(ch) {
                mono.push(f[..mix_ch].iter().sum::<f32>() * inv);
            }
            // Only apply echo-guard muting in Normal device mode — Process Loopback ALREADY
            // excludes Voice.exe at the Windows kernel mixer level so Voice never hears itself!
            if !is_process_loopback
                && now_epoch_ms() < echo_guard_until_ms.load(Ordering::Relaxed)
            {
                mono.fill(0.0);
            }
            if let Some(r48) = rs_to_48.as_mut() {
                r48.process(&mono, &mut buf48);
            } else {
                buf48.extend_from_slice(&mono);
            }

            clean48.clear();
            let mut pos48 = 0;
            while buf48.len() - pos48 >= 480 {
                let hop = &buf48[pos48..pos48 + 480];
                let hop_pk = peak(hop);
                if hop_pk < 1e-5 {
                    silent_hops = silent_hops.saturating_add(1);
                } else {
                    silent_hops = 0;
                }
                if let Some(dn) = denoiser.as_mut() {
                    if silent_hops > 25 {
                        // Pure digital silence for >250 ms — 0% CPU bypass!
                        hop_out.fill(0.0);
                    } else {
                        dn.process(hop, &mut hop_out);
                    }
                    clean48.extend_from_slice(&hop_out);
                } else {
                    clean48.extend_from_slice(hop);
                }
                pos48 += 480;
            }
            if pos48 > 0 {
                buf48.drain(..pos48);
            }
            if !clean48.is_empty() {
                peak_meter.fetch_max(peak(&clean48));
                rs_to_16.process(&clean48, &mut buf16);
            }
            let mut pos = 0;
            while buf16.len() - pos >= ASR_CHUNK_SAMPLES {
                runtime.push_f32(1, &buf16[pos..pos + ASR_CHUNK_SAMPLES]);
                pos += ASR_CHUNK_SAMPLES;
            }
            if pos > 0 {
                buf16.drain(..pos);
            }
        } else {
            // WASAPI loopback stops emitting packets during pure silence; feed silence frames every 10 ms
            // so Silero VAD can trigger end-of-utterance cleanly with minimal delay!
            if last_packet.elapsed() >= Duration::from_millis(10) {
                last_packet = Instant::now();
                runtime.push_f32(1, &silent_frame);
            }
            thread::sleep(Duration::from_millis(2));
        }
    }
    Ok(false)
}

/// Dedicated lightweight render stream for local headphone playback (Test Clone, Hear Translated Voice,
/// or optional Incoming English Dub) — completely independent of Clean Mic's "Hear myself".
fn spawn_local_audio_render(
    device: Option<String>,
    echo_guard_until_ms: Arc<AtomicU64>,
) -> (Arc<AtomicBool>, rtrb::Producer<f32>, JoinHandle<()>) {
    let stop = Arc::new(AtomicBool::new(false));
    let (prod, mut cons) = rtrb::RingBuffer::<f32>::new(MODEL_RATE as usize * 20);
    let stop_c = stop.clone();
    let handle = thread::Builder::new()
        .name("translator-local-play".into())
        .spawn(move || {
            let _com = ComGuard::new();
            while !stop_c.load(Ordering::Acquire) {
                // Stay idle (don't even open WASAPI render stream) until audio actually arrives!
                if cons.slots() == 0 {
                    thread::sleep(Duration::from_millis(3));
                    continue;
                }
                let mut render = match Render::open(device.as_deref(), false) {
                    Ok(r) => r,
                    Err(e) => {
                        log::warn!("local preview render open failed: {e:#}");
                        // Drain queued samples so ring doesn't stall.
                        if let Ok(c) = cons.read_chunk(cons.slots()) {
                            c.commit_all();
                        }
                        thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                };
                let rate = render.format.rate;
                let mut rs = if rate != MODEL_RATE {
                    StreamResampler::new(MODEL_RATE, rate, 480, 1.001).ok()
                } else {
                    None
                };
                if render.start().is_err() {
                    continue;
                }
                let mut buf48 = vec![0.0f32; 480];
                let mut out_q: VecDeque<f32> = VecDeque::with_capacity(rate as usize);
                let mut tmp = Vec::with_capacity(2048);
                let mut idle_since: Option<Instant> = None;

                while !stop_c.load(Ordering::Acquire) {
                    while cons.slots() >= 480 && out_q.len() < rate as usize / 2 {
                        if let Ok(chunk) = cons.read_chunk(480) {
                            let (a, b) = chunk.as_slices();
                            buf48[..a.len()].copy_from_slice(a);
                            buf48[a.len()..480].copy_from_slice(b);
                            chunk.commit_all();
                        }
                        if let Some(r) = rs.as_mut() {
                            tmp.clear();
                            r.process(&buf48, &mut tmp);
                            out_q.extend(tmp.iter().copied());
                        } else {
                            out_q.extend(buf48.iter().copied());
                        }
                    }
                    // Also flush partial tail (< 480 samples) if playback paused.
                    if cons.slots() > 0 && cons.slots() < 480 && out_q.is_empty() {
                        let n = cons.slots();
                        buf48.fill(0.0);
                        if let Ok(chunk) = cons.read_chunk(n) {
                            let (a, b) = chunk.as_slices();
                            buf48[..a.len()].copy_from_slice(a);
                            buf48[a.len()..n].copy_from_slice(b);
                            chunk.commit_all();
                        }
                        out_q.extend(buf48[..n].iter().copied());
                    }

                    if out_q.is_empty() {
                        let t = *idle_since.get_or_insert_with(Instant::now);
                        if t.elapsed() > Duration::from_secs(2) {
                            // Release WASAPI render endpoint when idle to stay 0% CPU.
                            break;
                        }
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    idle_since = None;
                    // Engage echo-guard for duration of playback + 220 ms acoustic tail.
                    echo_guard_until_ms.store(now_epoch_ms() + 260, Ordering::Relaxed);

                    let pad = match render.padding() {
                        Ok(p) => p as usize,
                        Err(_) => break,
                    };
                    let free = (render.buffer_frames as usize).saturating_sub(pad);
                    let want = free.min(out_q.len());
                    if want > 0 {
                        tmp.clear();
                        for _ in 0..want {
                            if let Some(v) = out_q.pop_front() {
                                tmp.push(v.clamp(-0.98, 0.98));
                            }
                        }
                        if render.write_mono(&tmp).is_err() {
                            break;
                        }
                    } else {
                        let _ = render.wait(50);
                    }
                }
            }
        })
        .expect("spawn local audio render");
    (stop, prod, handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_ref_trim_and_normalize_handles_silence() {
        let sr = MODEL_RATE as usize;
        // 1s silence + 2.5s 440 Hz tone + 1s silence
        let mut sig = vec![0.0f32; sr];
        for i in 0..(sr * 5 / 2) {
            sig.push(0.2 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin());
        }
        sig.extend(vec![0.0f32; sr]);
        let (wav_bytes, dur) = finalize_voice_ref_wav_bytes(&sig).unwrap();
        assert!(dur >= 2.3 && dur <= 3.1, "unexpected trimmed dur: {dur}");
        let probed = probe_wav_bytes_duration(&wav_bytes).unwrap();
        assert!((probed - dur).abs() < 0.05);
    }

    #[test]
    fn runtime_config_and_cohere_helpers() {
        let mut cfg = TranslationSettings::default();
        assert_eq!(cfg.quality_mode, "cohere_2b");
        assert_eq!(cfg.transcript_mode, "clean");
        cfg.quality_mode = "cohere_nano".to_string();
        cfg.transcript_mode = "verbatim".to_string();

        let rt_cfg = make_runtime_config(&cfg);
        assert_eq!(rt_cfg.quality_mode, "cohere_nano");
        assert_eq!(rt_cfg.transcript_mode, "verbatim");
        assert!(rt_cfg.back_translate_enabled);
        assert!(!rt_cfg.emotion_transfer_enabled);
        cfg.back_translate_enabled = false;
        cfg.emotion_transfer_enabled = true;
        let rt_off = make_runtime_config(&cfg);
        assert!(!rt_off.back_translate_enabled);
        assert!(rt_off.emotion_transfer_enabled);
        assert_eq!(
            rt_cfg.target_asr_repo(),
            "CohereLabs/cohere-transcribe-2.0-nano"
        );

        assert!(is_cohere_quality_mode("cohere_2b"));
        assert!(is_cohere_quality_mode("cohere_nano"));
        assert!(!is_cohere_quality_mode("accurate"));
        assert!(!is_cohere_quality_mode("balanced"));

        assert!(is_cohere_supported_lang("Auto"));
        assert!(is_cohere_supported_lang("English"));
        assert!(is_cohere_supported_lang("Japanese"));
        assert!(is_cohere_supported_lang("Arabic"));
        assert!(!is_cohere_supported_lang("Thai"));
        assert!(!is_cohere_supported_lang("Hindi"));

        assert_eq!(
            format_asr_model_label("cohere-transcribe-2.0"),
            "Cohere Transcribe 2.0 (2B)"
        );
        assert_eq!(
            format_asr_model_label("cohere-transcribe-2.0-nano"),
            "Cohere Transcribe 2.0 Nano"
        );
        assert_eq!(
            format_asr_model_label("Qwen3-ASR-1.7B-hf"),
            "Qwen3-ASR-1.7B"
        );

        let mut ui = TranslatorUiState::default();
        ui.state = WorkerState::Ready;
        ui.detail = "Pure-Rust CUDA · Cohere Transcribe 2.0 (2B) + HY-MT1.5-1.8B + VoxCPM2".to_string();
        ui.asr_model = format_asr_model_label("cohere-transcribe-2.0");
        ui.vram_mb = 6144;
        assert_eq!(
            ui.status_line(),
            "Pure-Rust CUDA · Cohere Transcribe 2.0 (2B) + HY-MT1.5-1.8B + VoxCPM2 · 6.0 GB VRAM"
        );
    }

    #[test]
    fn apply_runtime_event_preserves_back_translation_and_updates_selection() {
        let ui = Arc::new(Mutex::new(TranslatorUiState::default()));

        // 1. Initial outgoing final subtitle (with TTS TTFA, before async back-translation finishes)
        apply_runtime_event(
            &ui,
            RuntimeEvent::Subtitle {
                id: 7,
                direction: "outgoing".into(),
                is_final: true,
                speaker_id: 0,
                speaker_label: "You".into(),
                src_lang: "English".into(),
                tgt_lang: "Thai".into(),
                src_text: "See you soon!".into(),
                tgt_text: "แล้วเจอกันเร็วๆ นี้นะ".into(),
                back_translation: String::new(),
                prosody_tag: "Emphatic".into(),
                asr_ms: 40,
                mt_ms: 25,
                ttfa_ms: 210,
                timestamp: "12:00:01".into(),
                slang_notes: Vec::new(),
                spec_hit: false,
            },
        );
        assert_eq!(ui.lock().unwrap().subtitles.len(), 1);
        assert!(ui.lock().unwrap().subtitles[0].back_translation.is_empty());
        assert_eq!(ui.lock().unwrap().subtitles[0].prosody_tag, "Emphatic");

        // 2. Async back-translation arrives with matching (id, outgoing)
        apply_runtime_event(
            &ui,
            RuntimeEvent::Subtitle {
                id: 7,
                direction: "outgoing".into(),
                is_final: true,
                speaker_id: 0,
                speaker_label: "You".into(),
                src_lang: "English".into(),
                tgt_lang: "Thai".into(),
                src_text: "See you soon!".into(),
                tgt_text: "แล้วเจอกันเร็วๆ นี้นะ".into(),
                back_translation: "See you again soon!".into(),
                prosody_tag: "Emphatic".into(),
                asr_ms: 40,
                mt_ms: 25,
                ttfa_ms: 210,
                timestamp: "12:00:01".into(),
                slang_notes: Vec::new(),
                spec_hit: false,
            },
        );
        {
            let st = ui.lock().unwrap();
            assert_eq!(st.subtitles.len(), 1);
            assert_eq!(st.subtitles[0].back_translation, "See you again soon!");
            assert_eq!(st.subtitles[0].prosody_tag, "Emphatic");
            assert_eq!(st.subtitles[0].ttfa_ms, 210);
        }

        // 3. Subsequent event with empty back_translation & prosody_tag MUST NOT wipe them
        apply_runtime_event(
            &ui,
            RuntimeEvent::Subtitle {
                id: 7,
                direction: "outgoing".into(),
                is_final: true,
                speaker_id: 0,
                speaker_label: "You".into(),
                src_lang: "English".into(),
                tgt_lang: "Thai".into(),
                src_text: "See you soon!".into(),
                tgt_text: "แล้วเจอกันเร็วๆ นี้นะ".into(),
                back_translation: String::new(),
                prosody_tag: String::new(),
                asr_ms: 40,
                mt_ms: 25,
                ttfa_ms: 0,
                timestamp: "12:00:01".into(),
                slang_notes: Vec::new(),
                spec_hit: false,
            },
        );
        {
            let st = ui.lock().unwrap();
            assert_eq!(st.subtitles[0].back_translation, "See you again soon!");
            assert_eq!(st.subtitles[0].prosody_tag, "Emphatic");
            assert_eq!(st.subtitles[0].ttfa_ms, 210);
        }

        // 4. SelectionTranslation event populates selection state cleanly
        apply_runtime_event(
            &ui,
            RuntimeEvent::SelectionTranslation {
                id: 99,
                src_lang: "Spanish".into(),
                tgt_lang: "English".into(),
                src_text: "Que pasa hermano, todo bien?".into(),
                tgt_text: "What's up brother, all good?".into(),
                back_translation: String::new(),
                mt_ms: 68,
                timestamp: "12:00:05".into(),
                slang_notes: Vec::new(),
            },
        );
        {
            let st = ui.lock().unwrap();
            let sel = st.selection.as_ref().expect("selection must be populated");
            assert_eq!(sel.id, 99);
            assert_eq!(sel.src_lang, "Spanish");
            assert_eq!(sel.tgt_lang, "English");
            assert_eq!(sel.tgt_text, "What's up brother, all good?");
            assert_eq!(sel.mt_ms, 68);
        }

        // 5. TranslatorHandle::clear_selection clears selection cleanly
        let handle = TranslatorHandle::new();
        apply_runtime_event(
            &handle.ui,
            RuntimeEvent::SelectionTranslation {
                id: 100,
                src_lang: "English".into(),
                tgt_lang: "Japanese".into(),
                src_text: "Good morning".into(),
                tgt_text: "おはようございます".into(),
                back_translation: "Good morning".into(),
                mt_ms: 52,
                timestamp: "12:00:09".into(),
                slang_notes: Vec::new(),
            },
        );
        assert!(handle.ui_state().selection.is_some());
        handle.clear_selection();
        assert!(handle.ui_state().selection.is_none());
    }
}
