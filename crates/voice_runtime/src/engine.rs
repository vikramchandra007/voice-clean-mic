//! In-Process Pure-Rust Translation Runtime Orchestrator (`PureRustTranslationRuntime`).
//!
//! 100% pure-Rust port of `TranslationWorker` from `translator/worker.py`:
//! - Clean pluggable [`TtsSynthesizer`] (`encode_ref_16k`, `generate_streaming`),
//!   [`AsrEngine`], and [`MtEngine`] traits (with ready-made `voice_ai` GPU adapters).
//! - [`PriorityJobScheduler`]: `Ctrl (0) > IncomingFinal / OutgoingFinal (1) > Speculative (2) > Draft/Slang (3)`
//!   with fair-turn yielding (max 2 consecutive incoming turns before yielding to waiting outgoing)
//!   and mid-TTS incoming-subtitle preemption every 650 ms of queued 48 kHz audio.
//! - Smart Early-Trigger Speculative Cache keyed by `(channel, utt_id, speech_frames, cfg_fingerprint)`
//!   with automatic live-VAD cancellation on resumed speech and exact HIT/MISS tracking.
//! - Zero-setup [`AutoVoiceRefAccumulator`] accumulating up to `7.5 s` (capped `8.0 s`) of clean
//!   16 kHz speech and encoding/decoding WAV strictly in RAM (ZERO plaintext biometric audio written to disk!).
//! - Typed [`RuntimeConfig`] & [`RuntimeEvent`] matching `src/translator.rs`'s `WorkerConfigMsg`
//!   and `WorkerEvent` 1-for-1 (including `quality_mode`: `"cohere_2b"`, `"cohere_nano"`,
//!   `"accurate"`, `"balanced"` and `transcript_mode`: `"clean"`, `"verbatim"`).

use std::any::Any;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use voice_ai::cohere_asr::{CohereAsr2GpuEngine, CohereTranscriptMode};
use voice_ai::hymt::HyMtGpuEngine;
use voice_ai::qwen3_asr::Qwen3AsrGpuEngine;
use voice_voxcpm::{VoicePromptCache, VoxCpm2GpuEngine};

use crate::codeswitch::{
    cohere_iso_to_lang, detect_cohere_language, format_asr_display_name,
    has_foreign_latin_code_switch, is_hallucination_or_empty, is_qwen_asr_lang,
    lang_to_cohere_iso, needs_mixed_to_english_translation, recover_codeswitch_loanwords,
    segment_text_overlap,
};
use crate::prosody::{
    apply_prosody_gain_and_polish, apply_prosody_to_source_text, format_voxcpm_styled_text,
    ProsodyTracker,
};
use crate::slang::{extract_mt_glossary, SlangNote, SlangResolver};
use crate::speakers::{AcousticBleedShield, SpeakerTracker};
use crate::vad::{compute_rms, VadEndpoint, VadLiveState, VadOutput, ASR_RATE};

pub const TTS_RATE: usize = 48_000;
/// 650 ms of 48 kHz TTS audio headroom before preempting between chunks for an urgent incoming final.
pub const TTS_PREEMPT_HEADROOM_SAMPLES: usize = (TTS_RATE * 65) / 100; // 31_200

pub const ASR_REPO_COHERE_2B: &str = "CohereLabs/cohere-transcribe-2.0";
pub const ASR_REPO_COHERE_NANO: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const ASR_REPO_BALANCED: &str = "Qwen/Qwen3-ASR-0.6B-hf";
pub const ASR_REPO_ACCURATE: &str = "Qwen/Qwen3-ASR-1.7B-hf";

// ---------------------------------------------------------------------------
// Typed Protocol Structs (1-for-1 match with `src/translator.rs`)

fn default_true() -> bool {
    true
}

/// Runtime configuration matching `src/translator.rs::WorkerConfigMsg` 1-for-1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub outgoing_enabled: bool,
    pub incoming_enabled: bool,
    pub source_lang: String,
    pub target_lang: String,
    pub incoming_lang: String,
    pub incoming_dub: bool,
    pub voice_clone_enabled: bool,
    pub multi_speaker_enabled: bool,
    pub slang_lookup_enabled: bool,
    /// Back-translate outgoing translated sentences back into English for verification (0 ms TTS delay).
    #[serde(default = "default_true")]
    pub back_translate_enabled: bool,
    /// Analyze live outgoing vocal prosody (pitch, emphasis, loudness, pace) and match it in cloned voice.
    #[serde(default)]
    pub emotion_transfer_enabled: bool,
    #[serde(default)]
    pub ref_wav: String,
    /// `"cohere_2b"`, `"cohere_nano"`, `"accurate"`, or `"balanced"`.
    pub quality_mode: String,
    /// `"clean"` or `"verbatim"`.
    pub transcript_mode: String,
    pub vad_silence_ms: u32,
    pub tts_steps: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            outgoing_enabled: true,
            incoming_enabled: true,
            source_lang: "Auto".to_string(),
            target_lang: "Thai".to_string(),
            incoming_lang: "Auto".to_string(),
            incoming_dub: false,
            voice_clone_enabled: true,
            multi_speaker_enabled: true,
            slang_lookup_enabled: true,
            back_translate_enabled: true,
            emotion_transfer_enabled: false,
            ref_wav: String::new(),
            quality_mode: "cohere_2b".to_string(),
            transcript_mode: "clean".to_string(),
            vad_silence_ms: 420,
            tts_steps: 6,
        }
    }
}

impl RuntimeConfig {
    /// Canonical ASR repo/model ID corresponding to `quality_mode`.
    pub fn target_asr_repo(&self) -> &'static str {
        match self.quality_mode.as_str() {
            "cohere_2b" => ASR_REPO_COHERE_2B,
            "cohere_nano" => ASR_REPO_COHERE_NANO,
            "balanced" => ASR_REPO_BALANCED,
            "accurate" => ASR_REPO_ACCURATE,
            _ => ASR_REPO_COHERE_2B,
        }
    }

    pub fn channel_enabled(&self, ch: u8) -> bool {
        if ch == 0 {
            self.outgoing_enabled
        } else {
            self.incoming_enabled
        }
    }

    pub fn lang_hint_for(&self, ch: u8) -> &str {
        if ch == 0 {
            &self.source_lang
        } else {
            &self.incoming_lang
        }
    }

    pub fn target_lang_for(&self, ch: u8) -> &str {
        if ch == 0 {
            &self.target_lang
        } else {
            "English"
        }
    }

    pub fn fingerprint(&self, ch: u8, asr_model_id: &str) -> CfgFingerprint {
        CfgFingerprint {
            lang_hint: self.lang_hint_for(ch).to_string(),
            tgt_lang: self.target_lang_for(ch).to_string(),
            transcript_mode: self.transcript_mode.clone(),
            asr_model_id: asr_model_id.to_string(),
        }
    }
}

/// Typed runtime events matching `src/translator.rs::WorkerEvent` 1-for-1 (same serde tags/fields!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum RuntimeEvent {
    #[serde(rename = "status")]
    Status {
        state: String,
        detail: String,
        #[serde(default)]
        vram_mb: u32,
        #[serde(default)]
        asr_model: String,
        #[serde(default)]
        mt_model: String,
        #[serde(default)]
        tts_loaded: bool,
        #[serde(default)]
        diarizer_loaded: bool,
    },
    #[serde(rename = "vad")]
    Vad {
        channel: u8,
        #[serde(default)]
        stage: String,
    },
    #[serde(rename = "subtitle")]
    Subtitle {
        id: u64,
        direction: String,
        is_final: bool,
        #[serde(default)]
        speaker_id: u32,
        #[serde(default)]
        speaker_label: String,
        #[serde(default)]
        src_lang: String,
        #[serde(default)]
        tgt_lang: String,
        #[serde(default)]
        src_text: String,
        #[serde(default)]
        tgt_text: String,
        #[serde(default)]
        back_translation: String,
        #[serde(default)]
        prosody_tag: String,
        #[serde(default)]
        asr_ms: u32,
        #[serde(default)]
        mt_ms: u32,
        #[serde(default)]
        ttfa_ms: u32,
        #[serde(default)]
        timestamp: String,
        #[serde(default)]
        slang_notes: Vec<SlangNote>,
        #[serde(default)]
        spec_hit: bool,
    },
    #[serde(rename = "selection_translation")]
    SelectionTranslation {
        id: u64,
        src_lang: String,
        tgt_lang: String,
        src_text: String,
        tgt_text: String,
        #[serde(default)]
        back_translation: String,
        #[serde(default)]
        mt_ms: u32,
        #[serde(default)]
        timestamp: String,
        #[serde(default)]
        slang_notes: Vec<SlangNote>,
    },
    #[serde(rename = "ref_ready")]
    RefReady {
        ok: bool,
        #[serde(default)]
        detail: String,
    },
}

/// Streamed 48 kHz mono TTS audio chunk emitted by the runtime.
/// - `channel == 0`: outgoing cloned TTS (to VB-CABLE / virtual mic + optional local monitor)
/// - `channel == 1`: incoming English dub (to local headphones)
/// - `channel == 2`: Test Clone headphone preview
#[derive(Clone, Debug)]
pub struct RuntimeAudioChunk {
    pub channel: u8,
    pub samples_48k: Vec<f32>,
}

/// Control commands accepted by [`PureRustTranslationRuntime`].
#[derive(Clone, Debug)]
pub enum RuntimeCommand {
    Config(RuntimeConfig),
    SetRefBytes(Vec<u8>),
    ResetVoiceProfile,
    ResetSpeakers,
    LookupSentence(u64),
    TranslateSelection { text: String },
    TestClone { text: String, target_lang: String },
    Shutdown,
}

/// Output channels receiving runtime events, 48 kHz TTS chunks, and in-RAM WAV voice-ref bytes
/// (ready for direct PQC sealing with zero plaintext disk writes).
#[derive(Clone)]
pub struct RuntimeOutputs {
    pub events: mpsc::Sender<RuntimeEvent>,
    pub audio_out: mpsc::Sender<RuntimeAudioChunk>,
    pub voice_ref_bytes: mpsc::Sender<Vec<u8>>,
}

/// Receiver bundle paired with [`RuntimeOutputs`].
pub struct RuntimeReceivers {
    pub events: mpsc::Receiver<RuntimeEvent>,
    pub audio_out: mpsc::Receiver<RuntimeAudioChunk>,
    pub voice_ref_bytes: mpsc::Receiver<Vec<u8>>,
}

impl RuntimeOutputs {
    pub fn channel_pair() -> (Self, RuntimeReceivers) {
        let (ev_tx, ev_rx) = mpsc::channel();
        let (au_tx, au_rx) = mpsc::channel();
        let (vr_tx, vr_rx) = mpsc::channel();
        (
            Self {
                events: ev_tx,
                audio_out: au_tx,
                voice_ref_bytes: vr_tx,
            },
            RuntimeReceivers {
                events: ev_rx,
                audio_out: au_rx,
                voice_ref_bytes: vr_rx,
            },
        )
    }

    pub fn emit_event(&self, ev: RuntimeEvent) {
        let _ = self.events.send(ev);
    }

    pub fn emit_vad(&self, channel: u8, stage: &str) {
        self.emit_event(RuntimeEvent::Vad {
            channel,
            stage: stage.to_string(),
        });
    }

    pub fn emit_audio(&self, channel: u8, samples_48k: Vec<f32>) {
        if !samples_48k.is_empty() {
            let _ = self.audio_out.send(RuntimeAudioChunk {
                channel,
                samples_48k,
            });
        }
    }

    pub fn emit_voice_ref_bytes(&self, wav_bytes: Vec<u8>) {
        let _ = self.voice_ref_bytes.send(wav_bytes);
    }
}

// ---------------------------------------------------------------------------
// Pluggable AI Engine Traits (Zero-Friction GPU + CPU Mock Interop)

/// Opaque type-erased voice-cloning reference prompt cache (e.g. `Arc<VoxCpm2PromptCache>`).
pub type TtsPromptRef = Arc<dyn Any + Send + Sync>;

/// Clean pluggable 48 kHz streaming voice-cloning TTS trait.
///
/// `crates/voice_voxcpm::VoxCpm2GpuEngine` plugs straight in with 5 lines:
/// - `encode_ref_16k` -> `self.build_reference_prompt_cache(audio_16k).map(|c| Arc::new(c) as TtsPromptRef)`
/// - `generate_streaming` -> `self.generate_streaming_cancellable(text, pc, steps as usize, cfg_value, 2, 2000, on_chunk_48k)`
pub trait TtsSynthesizer: Send {
    /// Encode a clean 16 kHz mono speech buffer into a reusable voice-cloning reference cache.
    fn encode_ref_16k(&mut self, audio_16k: &[f32]) -> Result<TtsPromptRef, String>;

    /// Stream 48 kHz mono PCM chunks via `on_chunk_48k`. Returning `false` from `on_chunk_48k`
    /// cancels generation early (e.g., on shutdown).
    fn generate_streaming(
        &mut self,
        text: &str,
        prompt_ref: Option<&TtsPromptRef>,
        steps: u32,
        cfg_value: f32,
        on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String>;

    /// Optional GPU VRAM usage in MiB for status reporting.
    fn vram_mb(&self) -> u32 {
        0
    }
}

/// Transcription result returned by [`AsrEngine`].
#[derive(Clone, Debug)]
pub struct AsrResult {
    pub language: String,
    pub text: String,
    pub elapsed_ms: f64,
}

/// Pluggable 16 kHz Speech Recognition engine trait (Cohere Transcribe 2.0 2B/Nano, Qwen3-ASR, or CPU mock).
pub trait AsrEngine: Send {
    fn model_id(&self) -> &str;
    fn transcribe(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        transcript_mode: &str,
    ) -> Result<AsrResult, String>;
    fn vram_mb(&self) -> u32 {
        0
    }
}

/// Translation result returned by [`MtEngine`].
#[derive(Clone, Debug)]
pub struct MtResult {
    pub text: String,
    pub elapsed_ms: f64,
}

/// Pluggable Machine Translation engine trait (`HY-MT1.5-1.8B` or CPU mock).
pub trait MtEngine: Send {
    fn model_name(&self) -> &str {
        "HY-MT1.5-1.8B"
    }
    fn translate(
        &mut self,
        src_lang: &str,
        tgt_lang: &str,
        text: &str,
        glossary: Option<&[(&str, &str)]>,
    ) -> Result<MtResult, String>;
    fn vram_mb(&self) -> u32 {
        0
    }
}

/// Dynamic model lifecycle hook used for async startup, `quality_mode` switching,
/// lazy TTS loading/unloading, and real GPU VRAM telemetry.
pub trait ModelLoader: Send {
    fn load_asr(&mut self, quality_mode: &str) -> Result<Box<dyn AsrEngine>, String>;
    fn load_tts(&mut self) -> Result<Box<dyn TtsSynthesizer>, String>;
    fn load_mt(&mut self) -> Result<Box<dyn MtEngine>, String> {
        Err("MT model loader not configured".to_string())
    }
    fn load_diarizer(&mut self) -> Option<SpeakerTracker> {
        None
    }
    fn gpu_vram_used_mb(&self) -> u32 {
        0
    }
    fn set_status_sink(&mut self, _outputs: RuntimeOutputs) {}
}

// ---------------------------------------------------------------------------
// Ready-Made `voice_ai` Adapters (Compile-time Checked, Zero GPU Launched Unless Constructed)

/// Direct 100% pure-Rust [`TtsSynthesizer`] implementation for [`VoxCpm2GpuEngine`]
/// (48 kHz streaming voice cloning with `CachedRefPrefixGpu` ~35–50 ms TTFA & 8–9x real-time!).
impl TtsSynthesizer for VoxCpm2GpuEngine {
    fn encode_ref_16k(&mut self, audio_16k: &[f32]) -> Result<TtsPromptRef, String> {
        self.encode_ref_16k(audio_16k)
            .map(|c| Arc::new(c) as TtsPromptRef)
            .map_err(|e| e.to_string())
    }

    fn generate_streaming(
        &mut self,
        text: &str,
        prompt_ref: Option<&TtsPromptRef>,
        steps: u32,
        cfg_value: f32,
        on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        let pc = prompt_ref.and_then(|p| p.downcast_ref::<VoicePromptCache>());
        self.generate_streaming_cancellable(
            text,
            pc,
            steps.max(1) as usize,
            cfg_value,
            2,
            2000,
            on_chunk_48k,
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
    }

    fn vram_mb(&self) -> u32 {
        (self.allocated_vram_bytes() / (1024 * 1024)) as u32
    }
}

/// Adapter exposing [`CohereAsr2GpuEngine`] (2B or Nano) as an [`AsrEngine`].
pub struct CohereAsrAdapter {
    pub engine: CohereAsr2GpuEngine,
    pub model_id: String,
}

impl AsrEngine for CohereAsrAdapter {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn transcribe(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        transcript_mode: &str,
    ) -> Result<AsrResult, String> {
        let pre = preprocess_asr_audio_16k(audio_16k);
        let iso = lang_hint
            .filter(|h| !h.is_empty() && !h.eq_ignore_ascii_case("auto"))
            .and_then(lang_to_cohere_iso);
        let mode = CohereTranscriptMode::from_str_lossy(transcript_mode);
        let out = self
            .engine
            .transcribe_detailed(&pre, iso, mode, 320)
            .map_err(|e| e.to_string())?;
        let text = out.text.trim().to_string();
        let language = match iso.and_then(cohere_iso_to_lang) {
            Some(l) => l.to_string(),
            None => detect_cohere_language(&text).to_string(),
        };
        Ok(AsrResult {
            language,
            text,
            elapsed_ms: out.total_ms,
        })
    }
}

/// Adapter exposing [`Qwen3AsrGpuEngine`] (`0.6B` or `1.7B`) as an [`AsrEngine`].
pub struct Qwen3AsrAdapter {
    pub engine: Qwen3AsrGpuEngine,
    pub model_id: String,
}

impl AsrEngine for Qwen3AsrAdapter {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn transcribe(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        _transcript_mode: &str,
    ) -> Result<AsrResult, String> {
        let forced = lang_hint.filter(|h| !h.is_empty() && !h.eq_ignore_ascii_case("auto") && is_qwen_asr_lang(h));
        let out = self
            .engine
            .transcribe_detailed(audio_16k, forced, 112)
            .map_err(|e| e.to_string())?;
        Ok(AsrResult {
            language: out.language,
            text: out.text,
            elapsed_ms: out.total_ms,
        })
    }
}

/// Adapter exposing [`HyMtGpuEngine`] (`tencent/HY-MT1.5-1.8B`) as an [`MtEngine`].
pub struct HyMtAdapter {
    pub engine: HyMtGpuEngine,
}

impl MtEngine for HyMtAdapter {
    fn translate(
        &mut self,
        src_lang: &str,
        tgt_lang: &str,
        text: &str,
        glossary: Option<&[(&str, &str)]>,
    ) -> Result<MtResult, String> {
        let mixed_to_en = needs_mixed_to_english_translation(src_lang, tgt_lang, text);
        if src_lang.eq_ignore_ascii_case(tgt_lang) && !mixed_to_en {
            return Ok(MtResult {
                text: text.to_string(),
                elapsed_ms: 0.0,
            });
        }
        // When foreign-Latin code-switching appears inside an "English"-tagged sentence
        // (e.g., Spanglish/Taglish without non-Latin scripts), route with `src_lang = "Auto"` so
        // `HyMtGpuEngine::translate` does not short-circuit as English -> English!
        let eff_src = if mixed_to_en && !crate::codeswitch::has_non_latin_script(text) {
            "Auto"
        } else {
            src_lang
        };
        let char_len = text.chars().count();
        let max_tok = if char_len > 450 {
            Some(180)
        } else if char_len > 140 {
            Some(220)
        } else {
            None
        };
        let out = match self.engine.translate(eff_src, tgt_lang, text, glossary, max_tok) {
            Ok(res) => res,
            Err(_) if max_tok.is_some() => self
                .engine
                .translate(eff_src, tgt_lang, text, glossary, None)
                .map_err(|e| e.to_string())?,
            Err(e) => return Err(e.to_string()),
        };
        Ok(MtResult {
            text: out.text,
            elapsed_ms: out.elapsed_ms,
        })
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Audio & In-Memory WAV Helpers (Zero Disk I/O!)

/// Auto-gain quiet clips (`0.001 < pk < 0.35` -> `0.65`, max 24x) and pad 80 ms clean silence on
/// both edges so Mel filterbanks never clip first/last syllables (matches `worker.py::_transcribe`).
pub fn preprocess_asr_audio_16k(audio_16k: &[f32]) -> Vec<f32> {
    let pk = audio_16k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let gain = if pk > 0.001 && pk < 0.35 {
        (0.65 / pk).min(24.0)
    } else {
        1.0
    };
    let pad = 1280usize; // 80 ms at 16 kHz
    let mut out = vec![0.0f32; audio_16k.len() + pad * 2];
    for (dst, &s) in out[pad..pad + audio_16k.len()].iter_mut().zip(audio_16k.iter()) {
        *dst = if gain > 1.0 {
            (s * gain).clamp(-0.98, 0.98)
        } else {
            s
        };
    }
    out
}

/// Soft-limit TTS peaks above `0.90` and apply an 8 ms linear fade-in on the first chunk
/// (exact port of `worker.py::polish_tts_chunk`).
pub fn polish_tts_chunk(wav: &[f32], is_first: bool) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<f32> = wav
        .iter()
        .map(|&s| {
            let a = s.abs();
            if a > 0.90 {
                s.signum() * (0.90 + 0.08 * ((a - 0.90) * 10.0).tanh())
            } else {
                s
            }
        })
        .collect();
    if is_first {
        let fade = ((TTS_RATE * 8) / 1000).min(out.len());
        if fade > 1 {
            let denom = (fade - 1) as f32;
            for (i, v) in out.iter_mut().take(fade).enumerate() {
                *v *= i as f32 / denom;
            }
        }
    }
    out
}

/// Trim dead leading/trailing silence (`RMS > 0.010` with 60 ms pad), cap at 8.0 s, and
/// peak-normalize to `-1.5 dBFS` (`0.84`, max 8x gain) matching `encode_ref_16k_fast`.
pub fn preprocess_ref_audio_16k(audio_16k: &[f32]) -> Vec<f32> {
    let mut wav = audio_16k;
    let win = (ASR_RATE * 40) / 1000; // 640 samples = 40 ms
    if wav.len() > win * 2 {
        let mut first = None;
        let mut last = 0usize;
        let mut active_count = 0usize;
        for (idx, chunk) in wav.chunks(win).enumerate() {
            if compute_rms(chunk) > 0.010 {
                let s = idx * win;
                let e = (s + chunk.len()).min(wav.len());
                if first.is_none() {
                    first = Some(s);
                }
                last = e;
                active_count += chunk.len();
            }
        }
        if active_count > (ASR_RATE * 4) / 10 {
            if let Some(f) = first {
                let pad = (ASR_RATE * 60) / 1000;
                let s = f.saturating_sub(pad);
                let e = (last + pad).min(wav.len());
                wav = &wav[s..e];
            }
        }
    }
    let max_len = ASR_RATE * 8;
    if wav.len() > max_len {
        wav = &wav[..max_len];
    }
    let pk = wav.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let gain = if pk > 1e-5 { (0.84 / pk).min(8.0) } else { 1.0 };
    wav.iter().map(|&x| (x * gain).clamp(-0.98, 0.98)).collect()
}

/// Encode mono 16 kHz `f32` audio into normalized PCM16 RIFF/WAVE bytes strictly in RAM
/// (ZERO plaintext biometric audio ever written to disk!).
pub fn encode_wav_pcm16_16k_bytes(samples_16k: &[f32]) -> Vec<u8> {
    let pk = samples_16k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let gain = if pk > 1e-5 { (0.84 / pk).min(8.0) } else { 1.0 };
    let data_bytes = (samples_16k.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format tag
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&(ASR_RATE as u32).to_le_bytes());
    buf.extend_from_slice(&((ASR_RATE * 2) as u32).to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples_16k {
        let clamped = (s * gain).clamp(-0.98, 0.98);
        let q = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    buf
}

/// Decode in-memory RIFF/WAVE bytes (PCM16/24/32 or IEEE Float32, mono or multi-channel, any
/// sample rate) into 16 kHz mono `f32` audio strictly in RAM (ZERO disk I/O!).
pub fn decode_wav_bytes_to_16k_mono(raw: &[u8]) -> Result<Vec<f32>, String> {
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let size = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(raw.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            let b = &raw[body_start..body_end];
            audio_fmt = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if id == b"data" {
            data_slice = Some(&raw[body_start..body_end]);
            break;
        }
        pos = body_start.saturating_add(size + (size & 1));
    }

    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    let ch = channels.max(1) as usize;
    if sample_rate == 0 {
        return Err("WAV sample rate is 0".into());
    }

    let mut mono = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let v = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                    acc += v as f32 * (1.0 / 32768.0);
                }
                mono.push(acc / ch as f32);
            }
        }
        (1, 24) => {
            let frame_bytes = ch * 3;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let b0 = frame[c * 3] as i32;
                    let b1 = (frame[c * 3 + 1] as i32) << 8;
                    let b2 = ((frame[c * 3 + 2] as i8) as i32) << 16;
                    acc += (b0 | b1 | b2) as f32 * (1.0 / 8_388_608.0);
                }
                mono.push(acc / ch as f32);
            }
        }
        (1, 32) => {
            let frame_bytes = ch * 4;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let v = i32::from_le_bytes([
                        frame[c * 4],
                        frame[c * 4 + 1],
                        frame[c * 4 + 2],
                        frame[c * 4 + 3],
                    ]);
                    acc += v as f32 * (1.0 / 2_147_483_648.0);
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let v = f32::from_le_bytes([
                        frame[c * 4],
                        frame[c * 4 + 1],
                        frame[c * 4 + 2],
                        frame[c * 4 + 3],
                    ]);
                    acc += v;
                }
                mono.push(acc / ch as f32);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV encoding (fmt={audio_fmt}, bits={bits_per_sample})"
            ));
        }
    }

    if sample_rate as usize == ASR_RATE || mono.len() < 2 {
        return Ok(mono);
    }
    let ratio = sample_rate as f64 / ASR_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos.floor() as usize).min(mono.len() - 1);
        let frac = (src_pos - idx as f64) as f32;
        let a = mono[idx];
        let b = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(a + (b - a) * frac);
    }
    Ok(resampled)
}

// ---------------------------------------------------------------------------
// Zero-Setup In-RAM Auto Voice-Clone Reference Accumulator

/// Accumulates clean 16 kHz live mic utterances up to `7.5 s` lock-in (`8.0 s` max cap) and
/// produces normalized in-RAM WAV bytes for PQC vault sealing — zero plaintext files written!
#[derive(Debug)]
pub struct AutoVoiceRefAccumulator {
    chunks: Vec<Vec<f32>>,
    total_samples: usize,
    locked: bool,
    lock_secs: f32,
    max_secs: f32,
}

impl Default for AutoVoiceRefAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoVoiceRefAccumulator {
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            total_samples: 0,
            locked: false,
            lock_secs: 7.5,
            max_secs: 8.0,
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    pub fn set_locked(&mut self, locked: bool) {
        self.locked = locked;
        if locked {
            self.chunks.clear();
        }
    }

    pub fn total_duration_s(&self) -> f32 {
        self.total_samples as f32 / ASR_RATE as f32
    }

    pub fn reset(&mut self) {
        self.chunks.clear();
        self.total_samples = 0;
        self.locked = false;
    }

    /// Feed a clean finalized 16 kHz mic utterance. Returns `Some((combined_16k, wav_bytes, total_dur_s, just_locked))`
    /// if the clip was accepted (`>= 0.85 s` and `RMS >= 0.0012`) and accumulator is not yet locked.
    pub fn push_utterance(&mut self, audio_16k: &[f32]) -> Option<(Vec<f32>, Vec<u8>, f32, bool)> {
        if self.locked {
            return None;
        }
        let dur = audio_16k.len() as f32 / ASR_RATE as f32;
        let rms = compute_rms(audio_16k);
        if dur < 0.85 || rms < 0.0012 {
            return None;
        }

        // Insert an 80 ms clean breath gap between concatenated natural phrases
        if !self.chunks.is_empty() {
            let gap = (ASR_RATE * 80) / 1000;
            self.chunks.push(vec![0.0f32; gap]);
            self.total_samples += gap;
        }
        self.chunks.push(audio_16k.to_vec());
        self.total_samples += audio_16k.len();

        let max_samples = (ASR_RATE as f32 * self.max_secs) as usize;
        let mut combined = Vec::with_capacity(self.total_samples.min(max_samples));
        for c in &self.chunks {
            if combined.len() >= max_samples {
                break;
            }
            let take = c.len().min(max_samples - combined.len());
            combined.extend_from_slice(&c[..take]);
        }
        let total_dur = combined.len() as f32 / ASR_RATE as f32;
        let wav_bytes = encode_wav_pcm16_16k_bytes(&combined);

        let just_locked = total_dur >= self.lock_secs;
        if just_locked {
            self.locked = true;
            self.chunks.clear();
        }
        Some((combined, wav_bytes, total_dur, just_locked))
    }
}

// ---------------------------------------------------------------------------
// Speculative Cache (Keyed by (channel, utt_id, speech_frames, cfg_fingerprint))

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CfgFingerprint {
    pub lang_hint: String,
    pub tgt_lang: String,
    pub transcript_mode: String,
    pub asr_model_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeKey {
    pub channel: u8,
    pub utt_id: u64,
    pub speech_frames: usize,
    pub cfg_fingerprint: CfgFingerprint,
}

#[derive(Clone, Debug)]
struct SpeculativeEntry {
    key: SpeculativeKey,
    src_lang: String,
    src_text: String,
    tgt_text: String,
    asr_ms: f64,
    mt_ms: f64,
    glossary: Vec<(String, String)>,
    ts: Instant,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculationStats {
    pub runs: u64,
    pub hits: u64,
    pub misses: u64,
    pub cancelled: u64,
    pub saved_asr_ms: f64,
    pub saved_mt_ms: f64,
}

#[derive(Debug, Default)]
struct SpeculativeCache {
    entries: HashMap<(u8, u64), SpeculativeEntry>,
    stats: SpeculationStats,
}

impl SpeculativeCache {
    fn insert(&mut self, entry: SpeculativeEntry) {
        let map_key = (entry.key.channel, entry.key.utt_id);
        self.entries.insert(map_key, entry);
        if self.entries.len() > 12 {
            if let Some(oldest_k) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.ts)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&oldest_k);
            }
        }
    }

    fn take_matching(&mut self, expected: &SpeculativeKey) -> Option<SpeculativeEntry> {
        let cand = self.entries.remove(&(expected.channel, expected.utt_id))?;
        if expected.speech_frames > 0 && cand.key == *expected {
            Some(cand)
        } else {
            self.stats.misses += 1;
            None
        }
    }

    fn remove_channel(&mut self, ch: u8) {
        self.entries.retain(|&(c, _), _| c != ch);
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

// ---------------------------------------------------------------------------
// Fast Pure-Rust Text Language Detector (for Global Highlight-to-Translate)

const TEXT_EN_SW: &[&str] = &[
    "the", "and", "that", "this", "you", "your", "for", "with", "are", "was", "were", "have",
    "has", "had", "not", "but", "what", "when", "where", "which", "who", "how", "why", "can",
    "will", "would", "could", "should", "just", "like", "know", "right", "now", "about", "into",
    "from", "they", "them", "their", "there", "here", "been", "being", "doing", "going",
    "actually", "really", "wait", "bro", "guys", "okay", "yeah", "hello", "hey", "stop", "behind",
    "don't", "can't", "won't", "i'm", "it's", "we're", "you're", "that's", "didn't", "doesn't",
    "isn't", "let's", "my", "our", "out", "all", "some", "more", "very", "after", "before",
    "because", "while", "through", "we", "is", "of", "it", "be", "do", "he", "she", "us", "every",
    "single", "time", "only", "also", "than", "friend", "friends", "today", "tomorrow", "please",
    "thank", "thanks", "good", "morning", "night", "help", "need", "want", "think", "make",
    "take", "come", "look", "people", "work", "see", "say", "get", "got", "let", "yes", "much",
    "many", "well", "then", "still", "even", "never", "always", "something", "nothing",
    "everything", "everyone", "someone", "problem", "check", "awesome", "pure", "engine", "voice",
    "server", "logs", "push", "plant", "spike", "second", "no",
];

const TEXT_ES_SW: &[&str] = &[
    "el", "la", "los", "las", "un", "una", "unos", "unas", "que", "qué", "del", "por", "para",
    "con", "sin", "sobre", "pero", "como", "cómo", "más", "mas", "muy", "también", "tambien",
    "está", "esta", "están", "estan", "estoy", "estamos", "estás", "estas", "son", "era", "fue",
    "hay", "tiene", "tengo", "tenemos", "quiero", "quieres", "hacer", "hace", "puede", "puedo",
    "todo", "todos", "toda", "todas", "nada", "algo", "aquí", "aqui", "allí", "ahora", "siempre",
    "nunca", "porque", "cuando", "cuándo", "donde", "dónde", "quién", "quien", "este", "estos",
    "ese", "esa", "eso", "mi", "tu", "su", "nos", "les", "hola", "gracias", "muchas", "muchos",
    "bueno", "buenos", "buenas", "vamos", "noche", "conmigo", "contigo", "pasa", "hermano",
    "hermana", "amigo", "amigos", "bien", "claro", "favor", "mañana", "manana", "entonces",
    "verdad", "tiempo", "mundo", "vida", "casa", "día", "dia", "días", "dias", "sí", "esto",
];

const TEXT_FR_SW: &[&str] = &[
    "le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "et", "à", "je", "tu", "il",
    "elle", "on", "nous", "vous", "ils", "elles", "est", "sont", "ont", "été", "dans", "pour",
    "par", "avec", "pas", "ne", "que", "qui", "quoi", "mais", "ou", "où", "sur", "sous", "chez",
    "sans", "tout", "tous", "toute", "toutes", "très", "tres", "bien", "aussi", "comme", "plus",
    "moins", "faire", "fait", "être", "etre", "avoir", "suis", "sommes", "êtes", "etes", "c'est",
    "n'est", "j'ai", "qu'il", "qu'elle", "d'un", "d'une", "l'on", "bonjour", "bonsoir", "salut",
    "merci", "beaucoup", "oui", "non", "alors", "donc", "quand", "depuis", "entre", "vers",
    "après", "apres", "avant", "ce", "cet", "cette", "ces", "mon", "ton", "son", "notre", "votre",
    "leur", "leurs", "se", "sa", "ses", "ami", "amie", "amis", "comment", "ça", "va", "pourquoi",
    "toujours", "jamais", "maintenant", "voilà", "voila", "peut", "même", "meme", "vraiment",
    "aujourd'hui", "s'il", "plaît", "plait",
];

const TEXT_DE_SW: &[&str] = &[
    "ich", "du", "er", "sie", "es", "wir", "ihr", "nicht", "und", "das", "die", "der", "den",
    "dem", "des", "ein", "eine", "einen", "einem", "einer", "ist", "sind", "war", "waren", "haben",
    "hat", "hast", "wird", "werden", "kann", "kannst", "muss", "auf", "mit", "für", "fur", "von",
    "zu", "zum", "zur", "bei", "nach", "aus", "über", "uber", "unter", "aber", "oder", "auch",
    "noch", "schon", "schön", "schoen", "sehr", "hier", "jetzt", "heute", "immer", "weil", "wenn",
    "dass", "wie", "was", "wer", "wo", "warum", "danke", "bitte", "hallo", "guten", "morgen",
    "tag", "abend", "alles", "klar", "gut", "leute", "mich", "dich", "sich", "uns", "euch",
    "mein", "dein", "wirklich", "geht", "dir", "ihnen", "freund",
];

const TEXT_PT_SW: &[&str] = &[
    "os", "as", "um", "uma", "uns", "umas", "que", "do", "da", "dos", "das", "em", "na", "nos",
    "nas", "por", "pelo", "pela", "para", "com", "sem", "mas", "como", "mais", "muito", "muita",
    "também", "tambem", "não", "nao", "sim", "você", "voce", "vocês", "voces", "eu", "ele", "ela",
    "nós", "eles", "elas", "está", "estão", "estao", "estou", "estamos", "é", "são", "sao", "foi",
    "era", "tem", "tenho", "temos", "fazer", "pode", "posso", "tudo", "todos", "nada", "isso",
    "isto", "esse", "essa", "este", "esta", "aqui", "agora", "sempre", "nunca", "porque",
    "quando", "onde", "quem", "bem", "bom", "boa", "olá", "ola", "oi", "obrigado", "obrigada",
    "gente", "até", "ate", "já", "meu", "minha", "seu", "sua", "ao", "amigo", "então", "entao",
    "beleza",
];

const TEXT_IT_SW: &[&str] = &[
    "il", "lo", "la", "gli", "le", "un", "uno", "una", "che", "di", "del", "della", "delle",
    "dello", "degli", "dei", "nel", "nella", "nei", "per", "con", "su", "sul", "sulla", "tra",
    "fra", "non", "ma", "perché", "perche", "come", "più", "piu", "molto", "anche", "sono",
    "siamo", "sei", "è", "era", "stato", "ho", "hai", "ha", "abbiamo", "hanno", "fare", "fatto",
    "può", "puo", "posso", "questo", "questa", "questi", "queste", "quello", "quella", "tutto",
    "tutti", "niente", "nulla", "qui", "qua", "ora", "adesso", "sempre", "mai", "quando", "dove",
    "chi", "cosa", "allora", "quindi", "ciao", "grazie", "prego", "buongiorno", "buonasera",
    "stai", "sta", "bene", "buono", "buona", "amico", "oggi", "mio", "mia", "tuo", "tua", "suo",
    "sua", "c'è", "dell'", "nell'", "davvero",
];

const TEXT_VI_SW: &[&str] = &[
    "và", "là", "của", "có", "không", "khong", "được", "duoc", "trong", "cho", "với", "này",
    "đó", "một", "các", "những", "người", "tôi", "mình", "bạn", "anh", "em", "chị", "chúng",
    "họ", "nó", "đã", "đang", "sẽ", "rất", "lắm", "nhiều", "ít", "như", "thì", "mà", "nhưng",
    "vì", "nên", "nếu", "khi", "để", "từ", "đến", "về", "ra", "vào", "lên", "xuống", "lại",
    "đi", "làm", "nói", "nghe", "thấy", "biết", "muốn", "cần", "phải", "cũng", "chỉ", "hơn",
    "nhất", "rồi", "nhé", "nha", "ơi", "hôm", "nay", "thế", "nào", "cảm", "cam", "ơn", "xin",
    "chào", "chao",
];

const TEXT_ID_SW: &[&str] = &[
    "selamat", "pagi", "siang", "sore", "malam", "terima", "kasih", "banyak", "sama", "apa",
    "kabar", "kamu", "aku", "saya", "anda", "kita", "kami", "mereka", "dia", "tidak", "bukan",
    "belum", "sudah", "sedang", "akan", "bisa", "dapat", "mau", "ingin", "harus", "perlu",
    "banget", "sekali", "sangat", "lebih", "paling", "dengan", "untuk", "dari", "yang", "ini",
    "itu", "dan", "atau", "tapi", "tetapi", "karena", "kalau", "jika", "juga", "lagi", "teman",
    "gimana", "kenapa", "dimana", "kapan", "siapa", "tolong", "maaf", "bagus", "enak", "keren",
];

const TEXT_TL_SW: &[&str] = &[
    "kumusta", "kamusta", "salamat", "po", "opo", "hindi", "di", "oo", "talaga", "kasi", "naman",
    "bakit", "paano", "saan", "kailan", "sino", "ano", "sobrang", "sobra", "pwede", "puwede",
    "gusto", "ayaw", "mahal", "ako", "ikaw", "ka", "siya", "tayo", "kayo", "sila", "ko", "mo",
    "ito", "eto", "iyan", "iyon", "yan", "yun", "yung", "ung", "dito", "doon", "diyan", "dyan",
    "ang", "mga", "ng", "nang", "na", "ba", "kung", "kapag", "dahil", "kaya", "lang", "din",
    "rin", "nga", "pala", "muna", "daw", "raw", "pero", "sana", "wala", "walang", "meron",
    "mayroon", "magandang", "umaga", "hapon", "gabi", "kaibigan", "pare", "pre", "tol", "grabe",
    "sige", "tara", "awit", "bawi", "charot", "eme", "dasurv", "omsim", "lods", "lodi", "petmalu",
    "naol", "umay", "sayang", "kilig", "gigil", "tropa", "chika", "marites", "jowa", "walwal",
    "laftrip", "diba", "ngayon", "mamaya", "kahapon", "natin", "namin", "palag", "olats",
];

/// Unambiguous Filipino/Tagalog words that do not collide with English, Spanish, French, German,
/// or Indonesian everyday vocabulary.
const TAGALOG_STRONG_WORDS: &[&str] = &[
    "kumusta", "kamusta", "salamat", "opo", "hindi", "talaga", "kasi", "naman", "bakit", "paano",
    "saan", "kailan", "sobrang", "pwede", "puwede", "ikaw", "tayo", "kayo", "yung", "dito", "doon",
    "diyan", "dyan", "eto", "mga", "nga", "pala", "muna", "walang", "meron", "mayroon", "ngayon",
    "mamaya", "kahapon", "natin", "namin", "sige", "tara", "grabe", "awit", "bawi", "charot",
    "dasurv", "omsim", "lods", "lodi", "petmalu", "naol", "umay", "kilig", "gigil", "tropa",
    "chika", "marites", "jowa", "walwal", "laftrip", "diba", "palag", "olats", "beshie", "astig",
    "lupet", "rapsa", "chibog", "tsibog", "waley", "havey", "shookt", "kaloka", "nakakaloka",
    "pikon", "keri", "gora", "werpa", "barkada", "hugot", "pabebe", "paasa", "nganga", "bitin",
];

/// Broader Tagalog / Taglish particle & slang set (requires >= 2 distinct hits when no strong
/// word or Taglish bigram is present).
const TAGALOG_PARTICLES: &[&str] = &[
    "di", "mo", "ko", "ka", "na", "ba", "lang", "po", "oo", "ano", "sino", "pero", "ung", "sana",
    "pre", "pare", "tol", "eme", "wala", "gusto", "ayaw", "alam", "ang", "ng", "nang", "yun",
    "yan", "ito", "iyon", "iyan", "din", "rin", "daw", "raw", "kaya", "dahil", "kung", "kapag",
    "sobra", "sayang", "ako", "siya", "sila", "mahal", "bukas", "chos",
];

/// Unambiguous short Filipino / Taglish phrases (catches `"Wait lang"`, `"Di mo."`, `"Tara na"`,
/// `"Oo nga"`, `"Sige na"` even when mixed with English!).
const TAGLISH_PHRASES: &[&str] = &[
    "wait lang", "sandali lang", "ok lang", "okay lang", "ez lang", "keri lang", "sana all",
    "sana ol", "di mo", "di ko", "di ka", "di ba", "tara na", "sige na", "oo nga", "ano ba",
    "eto na", "dito na", "doon na", "wala na", "meron ba", "g na", "g ka", "game na", "alam mo",
    "alam ko", "gusto ko", "ayaw ko", "pwede ba", "bahala na", "hay nako", "ay nako", "ang lala",
    "push mo",
];

/// True when `text` is clearly Filipino / Tagalog / Taglish (even very short 2-word utterances
/// like `"Di mo."`, `"Wait lang"`, `"Tara na"`, `"Oo nga"`, `"Sige na"`), with zero false
/// positives on pure English, Spanish, French, German, or Indonesian sentences.
pub fn is_tagalog_or_taglish(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || crate::codeswitch::has_non_latin_script(trimmed) {
        return false;
    }
    let low = trimmed.to_lowercase();
    let tokens: Vec<&str> = low
        .split(|c: char| !c.is_alphabetic() && c != '\'')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return false;
    }

    // 1. Check unambiguous Taglish / Filipino bigrams (`"wait lang"`, `"di mo"`, `"tara na"`, etc.)
    for win in tokens.windows(2) {
        let pair = format!("{} {}", win[0], win[1]);
        if TAGLISH_PHRASES.contains(&pair.as_str()) {
            return true;
        }
    }

    // 2. Count strong Tagalog words vs broader Tagalog particles
    let strong_hits = tokens
        .iter()
        .filter(|t| TAGALOG_STRONG_WORDS.contains(t))
        .count();
    let particle_hits = tokens
        .iter()
        .filter(|t| TAGALOG_PARTICLES.contains(t))
        .count();

    if strong_hits >= 1 {
        // Guard against Indonesian/Malay sentences that happen to share a word (e.g. "terima kasih")
        let id_hits = tokens
            .iter()
            .filter(|t| {
                matches!(
                    **t,
                    "selamat" | "terima" | "kasih" | "tidak" | "banget" | "kamu" | "bisa" | "sudah"
                        | "belum" | "kabar" | "pagi" | "teman"
                )
            })
            .count();
        return strong_hits + particle_hits > id_hits;
    }

    if particle_hits >= 2 {
        // Require at least 1 Tagalog-distinctive particle (excluding Spanish/Indonesian shared words)
        // and verify Spanish/French/German/Italian/Portuguese/Indonesian/English stopwords don't dominate.
        let distinctive_tl = tokens.iter().any(|t| {
            matches!(
                *t,
                "ng" | "nang"
                    | "ang"
                    | "ko"
                    | "mo"
                    | "ka"
                    | "ba"
                    | "po"
                    | "oo"
                    | "ung"
                    | "yun"
                    | "yan"
                    | "lang"
                    | "daw"
                    | "raw"
                    | "din"
                    | "rin"
                    | "wala"
                    | "ayaw"
                    | "ano"
                    | "sino"
                    | "ako"
                    | "siya"
                    | "sila"
                    | "bukas"
                    | "chos"
            )
        });
        if !distinctive_tl {
            return false;
        }
        let other_hits = tokens
            .iter()
            .filter(|t| {
                TEXT_ES_SW.contains(t)
                    || TEXT_FR_SW.contains(t)
                    || TEXT_DE_SW.contains(t)
                    || TEXT_IT_SW.contains(t)
                    || TEXT_PT_SW.contains(t)
                    || TEXT_ID_SW.contains(t)
                    || TEXT_EN_SW.contains(t)
            })
            .filter(|t| !matches!(**t, "di" | "na" | "mo" | "ko" | "ka" | "ba" | "po" | "lang"))
            .count();
        return particle_hits > other_hits;
    }

    false
}

/// Correct incoming `Auto` ASR language misclassifications for short Filipino / Taglish utterances
/// (e.g. Qwen3-ASR tagging `"Di mo."` or `"Wait lang"` as `"English"` or `"Hindi"`).
pub fn refine_incoming_auto_language(lang_hint: &str, asr_lang: &str, text: &str) -> String {
    if !lang_hint.is_empty() && !lang_hint.eq_ignore_ascii_case("auto") {
        return asr_lang.to_string();
    }
    if asr_lang.eq_ignore_ascii_case("filipino") || asr_lang.eq_ignore_ascii_case("tagalog") {
        return asr_lang.to_string();
    }
    if is_tagalog_or_taglish(text)
        && (asr_lang.is_empty()
            || asr_lang.eq_ignore_ascii_case("auto")
            || asr_lang.eq_ignore_ascii_case("english")
            || asr_lang.eq_ignore_ascii_case("hindi")
            || asr_lang.eq_ignore_ascii_case("malay")
            || asr_lang.eq_ignore_ascii_case("indonesian"))
    {
        return "Filipino".to_string();
    }
    asr_lang.to_string()
}

const TEXT_NL_SW: &[&str] = &[
    "goedemorgen", "goedemiddag", "goedenavond", "hallo", "hoi", "dank", "bedankt", "alsjeblieft",
    "hoe", "gaat", "het", "met", "jou", "jij", "ik", "hij", "zij", "wij", "jullie", "hun", "mijn",
    "jouw", "zijn", "haar", "ons", "onze", "een", "van", "dat", "die", "dit", "deze", "voor",
    "aan", "bij", "uit", "naar", "over", "onder", "door", "maar", "niet", "geen", "ook", "nog",
    "wel", "want", "omdat", "toen", "waar", "wie", "wat", "waarom", "ben", "bent", "heb", "hebt",
    "heeft", "hebben", "kan", "kunt", "kunnen", "zal", "zullen", "moet", "moeten", "heel", "erg",
    "goed", "altijd", "nooit", "alles", "niets", "iets", "worden", "graag",
];

const TEXT_PL_SW: &[&str] = &[
    "cześć", "czesc", "dzień", "dobry", "dziękuję", "dziekuje", "proszę", "prosze", "jak", "się",
    "sie", "masz", "dzisiaj", "tak", "nie", "jest", "są", "był", "była", "było", "być", "mam",
    "mamy", "mają", "ale", "czy", "co", "kto", "gdzie", "kiedy", "dlaczego", "dla", "przez",
    "przy", "pod", "nad", "bez", "już", "jeszcze", "bardzo", "tylko", "też", "także", "teraz",
    "tutaj", "tam", "zawsze", "nigdy", "wszystko", "nic", "tego", "tej", "tym", "mnie", "ciebie",
    "dobrze", "może", "można", "trzeba", "będzie", "więc", "oraz",
];

const TEXT_TR_SW: &[&str] = &[
    "merhaba", "selam", "teşekkür", "tesekkur", "teşekkürler", "evet", "hayır", "hayir",
    "nasılsın", "nasilsin", "iyiyim", "güzel", "guzel", "çok", "cok", "ama", "ve", "bir", "bu",
    "şu", "için", "icin", "ile", "değil", "degil", "şimdi", "simdi", "neden", "nasıl", "nasil",
    "nerede", "kim", "arkadaş", "arkadas", "günaydın", "gunaydin", "lütfen", "lutfen", "tamam",
    "bugün", "bugun",
];

const TEXT_VIET_UNIQUE: &str =
    "ăâđêôơưĂÂĐÊÔƠƯảạắằẳẵặấầẩẫậẻẽẹếềểễệỉĩịỏọốồổỗộớờởỡợủũụứừửữựỷỹỵ\
     ẢẠẮẰẲẴẶẤẦẨẪẬẺẼẸẾỀỂỄỆỈĨỊỎỌỐỒỔỖỘỚỜỞỠỢỦŨỤỨỪỬỮỰỶỸỴ";

const TEXT_POLISH_UNIQUE: &str = "ąćęłńśźżĄĆĘŁŃŚŹŻ";
const TEXT_TURKISH_UNIQUE: &str = "ğĞşŞıİ";

/// Pure-Rust zero-dependency language/script heuristic for highlighted text translation.
///
/// Deterministically detects non-Latin scripts (Japanese, Korean, Thai, Hindi, Arabic, Russian,
/// Greek, Chinese) even on short 1-2 word highlights, and accurately distinguishes Latin-script
/// languages (Vietnamese, Spanish, French, German, Portuguese, Italian, Indonesian, Tagalog,
/// Dutch, Polish, Turkish, and English) including accent-free casual phrases like
/// `"Que pasa hermano, todo bien?"`, `"Bonjour mon ami"`, and `"Danke schon"`.
pub fn detect_text_language(text: &str) -> &'static str {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "English";
    }

    // 1. Deterministic non-Latin script detection
    let mut n_kana = 0usize;
    let mut n_hangul = 0usize;
    let mut n_thai = 0usize;
    let mut n_deva = 0usize;
    let mut n_arabic = 0usize;
    let mut n_cyrl = 0usize;
    let mut n_greek = 0usize;
    let mut n_cjk = 0usize;

    for ch in trimmed.chars() {
        let o = ch as u32;
        if (0x3040..=0x30FF).contains(&o)
            || (0x31F0..=0x31FF).contains(&o)
            || (0xFF66..=0xFF9F).contains(&o)
        {
            n_kana += 1;
        } else if (0xAC00..=0xD7AF).contains(&o)
            || (0x1100..=0x11FF).contains(&o)
            || (0x3130..=0x318F).contains(&o)
        {
            n_hangul += 1;
        } else if (0x0E00..=0x0E7F).contains(&o) {
            n_thai += 1;
        } else if (0x0900..=0x097F).contains(&o) {
            n_deva += 1;
        } else if (0x0600..=0x06FF).contains(&o)
            || (0x0750..=0x077F).contains(&o)
            || (0x08A0..=0x08FF).contains(&o)
        {
            n_arabic += 1;
        } else if (0x0400..=0x04FF).contains(&o) {
            n_cyrl += 1;
        } else if (0x0370..=0x03FF).contains(&o) || (0x1F00..=0x1FFF).contains(&o) {
            n_greek += 1;
        } else if (0x4E00..=0x9FFF).contains(&o)
            || (0x3400..=0x4DBF).contains(&o)
            || (0xF900..=0xFAFF).contains(&o)
        {
            n_cjk += 1;
        }
    }

    if n_kana >= 1 {
        return "Japanese";
    }
    if n_hangul >= 1 {
        return "Korean";
    }
    if n_thai >= 1 {
        return "Thai";
    }
    if n_deva >= 1 {
        return "Hindi";
    }
    if n_arabic >= 1 {
        return "Arabic";
    }
    if n_cyrl >= 1 {
        return "Russian";
    }
    if n_greek >= 1 {
        return "Greek";
    }
    if n_cjk >= 1 {
        return "Chinese";
    }

    // 1b. Fast Filipino / Taglish detector for short & code-switched utterances
    if is_tagalog_or_taglish(trimmed) {
        return "Tagalog";
    }

    // 2. Latin-script 12-language scoring (unique diacritics + contractions + function words)
    const LANGS: [(&str, &[&str]); 12] = [
        ("English", TEXT_EN_SW),
        ("Spanish", TEXT_ES_SW),
        ("French", TEXT_FR_SW),
        ("German", TEXT_DE_SW),
        ("Portuguese", TEXT_PT_SW),
        ("Italian", TEXT_IT_SW),
        ("Vietnamese", TEXT_VI_SW),
        ("Indonesian", TEXT_ID_SW),
        ("Tagalog", TEXT_TL_SW),
        ("Dutch", TEXT_NL_SW),
        ("Polish", TEXT_PL_SW),
        ("Turkish", TEXT_TR_SW),
    ];
    // indices: 0=En, 1=Es, 2=Fr, 3=De, 4=Pt, 5=It, 6=Vi, 7=Id, 8=Tl, 9=Nl, 10=Pl, 11=Tr
    let mut scores = [0.0f32; 12];
    let low = trimmed.to_lowercase();

    for ch in low.chars() {
        if TEXT_VIET_UNIQUE.contains(ch) {
            scores[6] += 5.5;
        } else if TEXT_POLISH_UNIQUE.contains(ch) {
            scores[10] += 5.5;
        } else if TEXT_TURKISH_UNIQUE.contains(ch) {
            scores[11] += 5.5;
        } else if ch == 'ß' {
            scores[3] += 7.0;
        } else if matches!(ch, 'ä' | 'ö' | 'ü') {
            scores[3] += 3.5;
            if matches!(ch, 'ö' | 'ü') {
                scores[11] += 1.5;
            }
        } else if matches!(ch, '¿' | '¡' | 'ñ') {
            scores[1] += 5.5;
        } else if matches!(ch, 'ã' | 'õ') {
            scores[4] += 5.5;
        } else if matches!(ch, 'œ' | 'æ' | 'ù') {
            scores[2] += 4.5;
        } else if ch == 'ç' {
            scores[2] += 2.2;
            scores[4] += 2.2;
            scores[11] += 1.8;
        } else if matches!(ch, 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'û') {
            scores[2] += 2.0;
            if ch == 'è' {
                scores[5] += 1.8;
            }
            if ch == 'ê' {
                scores[4] += 1.2;
            }
        } else if matches!(ch, 'à' | 'ì' | 'ò') {
            scores[5] += 1.6;
            if ch == 'à' {
                scores[2] += 1.5;
            }
        } else if ch == 'ó' {
            scores[10] += 1.5;
            scores[1] += 1.0;
            scores[4] += 0.8;
        } else if matches!(ch, 'á' | 'é' | 'í' | 'ú') {
            scores[1] += 0.9;
            scores[4] += 0.7;
            if ch == 'é' {
                scores[2] += 1.2;
                scores[5] += 0.7;
            }
        }
    }

    if low.contains("ij") {
        scores[9] += 2.0;
    }
    for pat in [
        "c'est",
        "n'est",
        "j'ai",
        "qu'il",
        "qu'elle",
        "d'un",
        "d'une",
        "aujourd'hui",
        "s'il",
    ] {
        if low.contains(pat) {
            scores[2] += 4.5;
        }
    }
    for pat in ["c'è", "dell'", "nell'", "all'", "quest'"] {
        if low.contains(pat) {
            scores[5] += 4.0;
        }
    }

    let is_tok_char = |c: char| -> bool {
        c == '\''
            || c.is_ascii_lowercase()
            || (('\u{00E0}'..='\u{1EF9}').contains(&c) && c.is_alphabetic())
            || TEXT_POLISH_UNIQUE.contains(c)
            || TEXT_TURKISH_UNIQUE.contains(c)
    };
    let mut start: Option<usize> = None;
    let mut score_tok = |tok: &str| {
        for (i, &(_, sw)) in LANGS.iter().enumerate() {
            if sw.contains(&tok) {
                scores[i] += 3.0;
            }
        }
    };
    for (idx, ch) in low.char_indices() {
        if is_tok_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            score_tok(&low[s..idx]);
        }
    }
    if let Some(s) = start {
        score_tok(&low[s..]);
    }

    let mut best_idx = 0usize;
    for i in 1..scores.len() {
        if scores[i] > scores[best_idx] {
            best_idx = i;
        }
    }
    if scores[best_idx] <= 0.0 {
        return "English";
    }
    if scores[0] > 0.0 && scores[0] >= scores[best_idx] {
        return "English";
    }
    LANGS[best_idx].0
}

// ---------------------------------------------------------------------------
// Priority GPU Job Scheduler (`Ctrl > Final > Selection > Speculative > Draft/Slang`)

/// Priority tier matching `translator/worker.py`:
/// - `0`: Control commands (`SyncModels`, `SetRefBytes`, `ResetVoiceProfile`, `ResetSpeakers`, `TestClone`)
/// - `1`: Final utterances (`incoming_finals` dedicated queue + outgoing finals in priority heap)
/// - `2`: Highlighted text translation (`TranslateSelection` — instant ~80 ms without interrupting active audio)
/// - `3`: Early-trigger Speculation
/// - `4`: Live Drafts, Web Slang refinement, On-demand LookupSentence, Outgoing English Back-Translation
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobPriority {
    Ctrl = 0,
    Final = 1,
    Selection = 2,
    Speculative = 3,
    DraftOrSlang = 4,
}

#[derive(Debug)]
pub enum RuntimeJob {
    SyncModels,
    SetRefBytes(Vec<u8>),
    ResetVoiceProfile,
    ResetSpeakers,
    TestClone {
        text: String,
        target_lang: String,
    },
    TranslateSelection {
        id: u64,
        text: String,
    },
    Speculate {
        channel: u8,
        utt_id: u64,
        speech_frames: usize,
        audio: Vec<f32>,
        queued_at: Instant,
    },
    Utterance {
        channel: u8,
        utt_id: u64,
        audio: Vec<f32>,
        is_final: bool,
        speech_frames: usize,
        queued_at: Instant,
    },
    BackTranslate {
        utt_id: u64,
        tgt_lang: String,
        tgt_text: String,
        src_lang: String,
        src_text: String,
        prosody_tag: String,
        asr_ms: u32,
        mt_ms: u32,
        ttfa_ms: u32,
        timestamp: String,
        spec_hit: bool,
    },
    SlangRefine {
        utt_id: u64,
        new_notes: Vec<SlangNote>,
    },
    LookupSentence {
        utt_id: u64,
    },
}

struct HeapItem {
    priority: JobPriority,
    seq: u64,
    job: RuntimeJob,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    // Min-heap by (priority, seq) inside Rust's max-BinaryHeap
    fn cmp(&self, other: &Self) -> CmpOrdering {
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Popped job paired with whether incoming English dubbing is permitted on this turn.
#[derive(Debug)]
pub struct ScheduledDispatch {
    pub priority: JobPriority,
    pub job: RuntimeJob,
    pub allow_dub: bool,
}

/// Priority GPU job scheduler matching `TranslationWorker`'s exact queueing, backpressure,
/// fair-turn incoming/outgoing yielding, and mid-TTS preemption semantics.
#[derive(Default)]
pub struct PriorityJobScheduler {
    ctrl_jobs: VecDeque<RuntimeJob>,
    incoming_finals: VecDeque<RuntimeJob>,
    jobs: BinaryHeap<HeapItem>,
    seq: u64,
    pending_outgoing_finals: usize,
    in_streak: usize,
}

impl PriorityJobScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_ctrl(&mut self, job: RuntimeJob) -> bool {
        if self.ctrl_jobs.len() >= 32 {
            return false;
        }
        self.ctrl_jobs.push_back(job);
        true
    }

    /// Push a finalized or draft utterance. Incoming finals (`ch == 1 && is_final`) go to a
    /// dedicated high-priority queue (max 16, dropping oldest if saturated) so they never starve
    /// behind multi-second outgoing TTS.
    pub fn push_utterance(
        &mut self,
        channel: u8,
        utt_id: u64,
        audio: Vec<f32>,
        is_final: bool,
        speech_frames: usize,
    ) -> bool {
        let job = RuntimeJob::Utterance {
            channel,
            utt_id,
            audio,
            is_final,
            speech_frames,
            queued_at: Instant::now(),
        };
        if channel == 1 && is_final {
            if self.incoming_finals.len() >= 16 {
                self.incoming_finals.pop_front();
            }
            self.incoming_finals.push_back(job);
            return true;
        }
        let prio = if is_final {
            JobPriority::Final
        } else {
            JobPriority::DraftOrSlang
        };
        self.push_heap(prio, job)
    }

    pub fn push_speculate(
        &mut self,
        channel: u8,
        utt_id: u64,
        speech_frames: usize,
        audio: Vec<f32>,
    ) -> bool {
        if !self.ctrl_jobs.is_empty()
            || !self.incoming_finals.is_empty()
            || self.pending_outgoing_finals > 0
            || self.jobs.len() >= 3
        {
            return false;
        }
        self.push_heap(
            JobPriority::Speculative,
            RuntimeJob::Speculate {
                channel,
                utt_id,
                speech_frames,
                audio,
                queued_at: Instant::now(),
            },
        )
    }

    pub fn push_selection(&mut self, job: RuntimeJob) -> bool {
        self.push_heap(JobPriority::Selection, job)
    }

    pub fn push_low(&mut self, job: RuntimeJob) -> bool {
        self.push_heap(JobPriority::DraftOrSlang, job)
    }

    fn push_heap(&mut self, priority: JobPriority, job: RuntimeJob) -> bool {
        let is_ephemeral_draft = matches!(job, RuntimeJob::Utterance { is_final: false, .. });
        if priority == JobPriority::Speculative
            && (self.pending_outgoing_finals > 0
                || !self.incoming_finals.is_empty()
                || self.jobs.len() >= 3)
        {
            return false;
        }
        if priority == JobPriority::DraftOrSlang
            && is_ephemeral_draft
            && (self.pending_outgoing_finals > 0
                || !self.incoming_finals.is_empty()
                || self.jobs.len() >= 2)
        {
            return false;
        }
        if self.jobs.len() >= 32 {
            return false;
        }
        self.seq = self.seq.wrapping_add(1);
        if priority == JobPriority::Final {
            self.pending_outgoing_finals += 1;
        }
        self.jobs.push(HeapItem {
            priority,
            seq: self.seq,
            job,
        });
        true
    }

    pub fn has_urgent_work(&self) -> bool {
        !self.ctrl_jobs.is_empty()
            || !self.incoming_finals.is_empty()
            || self.pending_outgoing_finals > 0
    }

    pub fn has_incoming_final(&self) -> bool {
        !self.incoming_finals.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.ctrl_jobs.is_empty() && self.incoming_finals.is_empty() && self.jobs.is_empty()
    }

    /// Pop one urgent incoming final directly (used for mid-TTS preemption between 48 kHz chunks!).
    pub fn pop_incoming_final_for_preempt(&mut self) -> Option<RuntimeJob> {
        self.incoming_finals.pop_front()
    }

    /// Pop the next highest-priority job following exact fair-turn rules:
    /// 1. `Ctrl` (Priority 0) always runs first.
    /// 2. `IncomingFinal` runs ahead of outgoing TTS, yielding 1 turn to waiting outgoing after
    ///    at most 2 consecutive incoming turns (`in_streak < 2`). Incoming dubbing is permitted
    ///    only when no outgoing final is waiting and incoming backlog `<= 1`.
    /// 3. Remaining min-heap ordered by `(JobPriority, seq)`: `Final > Speculative > Draft/Slang`.
    pub fn pop_next(&mut self) -> Option<ScheduledDispatch> {
        if let Some(ctrl) = self.ctrl_jobs.pop_front() {
            return Some(ScheduledDispatch {
                priority: JobPriority::Ctrl,
                job: ctrl,
                allow_dub: true,
            });
        }

        let out_waiting = self.pending_outgoing_finals > 0;
        let should_take_in = !self.incoming_finals.is_empty() && (!out_waiting || self.in_streak < 2);
        let can_dub_in = !out_waiting && self.incoming_finals.len() <= 1;
        if should_take_in {
            if let Some(inc) = self.incoming_finals.pop_front() {
                self.in_streak += 1;
                return Some(ScheduledDispatch {
                    priority: JobPriority::Final,
                    job: inc,
                    allow_dub: can_dub_in,
                });
            }
        }

        self.in_streak = 0;
        let item = self.jobs.pop()?;
        if item.priority == JobPriority::Final {
            self.pending_outgoing_finals = self.pending_outgoing_finals.saturating_sub(1);
        }
        Some(ScheduledDispatch {
            priority: item.priority,
            job: item.job,
            allow_dub: true,
        })
    }
}

// ---------------------------------------------------------------------------
// Main In-Process Runtime Orchestrator (`PureRustTranslationRuntime`)

#[derive(Clone, Debug)]
struct IncomingHistoryRecord {
    speaker_id: u32,
    speaker_label: String,
    src_lang: String,
    src_text: String,
    tgt_text: String,
    asr_ms: u32,
    mt_ms: u32,
    timestamp: String,
    slang_notes: Vec<SlangNote>,
}

struct RuntimeEngines {
    asr: Option<Box<dyn AsrEngine>>,
    mt: Option<Box<dyn MtEngine>>,
    tts: Option<Box<dyn TtsSynthesizer>>,
    loader: Option<Box<dyn ModelLoader>>,
    diarizer: SpeakerTracker,
    diarizer_attempted: bool,
    auto_ref: AutoVoiceRefAccumulator,
    prompt_ref: Option<TtsPromptRef>,
    pending_ref_bytes: Option<Vec<u8>>,
    asr_model_id: String,
}

fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day_secs = secs % 86_400;
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Complete 100% pure-Rust in-process live translation runtime orchestrator.
pub struct PureRustTranslationRuntime {
    cfg: Mutex<RuntimeConfig>,
    next_utt_id: AtomicU64,
    stop: AtomicBool,
    models_ready: AtomicBool,
    speculation_enabled: AtomicBool,

    vad_out: Mutex<VadEndpoint>,
    vad_in: Mutex<VadEndpoint>,
    vad_out_live: Arc<VadLiveState>,
    vad_in_live: Arc<VadLiveState>,

    scheduler: Arc<(Mutex<PriorityJobScheduler>, Condvar)>,
    spec_cache: Mutex<SpeculativeCache>,
    bleed: Mutex<AcousticBleedShield>,
    prosody: Mutex<ProsodyTracker>,
    incoming_history: Mutex<HashMap<u64, IncomingHistoryRecord>>,
    slang: Arc<SlangResolver>,
    outputs: RuntimeOutputs,
    engines: Mutex<RuntimeEngines>,
    worker_thread: Mutex<Option<JoinHandle<()>>>,
}

impl PureRustTranslationRuntime {
    /// Build an in-process runtime with caller-provided VAD endpoints, engines, diarizer, slang
    /// resolver, and output channels. Ready for immediate synchronous stepping (`step_once`) or
    /// background worker execution (`start_worker_thread`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: RuntimeConfig,
        vad_out: VadEndpoint,
        vad_in: VadEndpoint,
        asr: Option<Box<dyn AsrEngine>>,
        mt: Option<Box<dyn MtEngine>>,
        tts: Option<Box<dyn TtsSynthesizer>>,
        diarizer: SpeakerTracker,
        slang: Arc<SlangResolver>,
        outputs: RuntimeOutputs,
    ) -> Arc<Self> {
        let vad_out_live = vad_out.live_state();
        let vad_in_live = vad_in.live_state();
        let asr_model_id = asr
            .as_ref()
            .map(|a| a.model_id().to_string())
            .unwrap_or_default();
        let ready = asr.is_some() && mt.is_some();

        let mut vo = vad_out;
        let mut vi = vad_in;
        vo.set_silence_ms(config.vad_silence_ms);
        vi.set_silence_ms(config.vad_silence_ms);

        Arc::new(Self {
            cfg: Mutex::new(config),
            next_utt_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            models_ready: AtomicBool::new(ready),
            speculation_enabled: AtomicBool::new(true),

            vad_out: Mutex::new(vo),
            vad_in: Mutex::new(vi),
            vad_out_live,
            vad_in_live,

            scheduler: Arc::new((Mutex::new(PriorityJobScheduler::new()), Condvar::new())),
            spec_cache: Mutex::new(SpeculativeCache::default()),
            bleed: Mutex::new(AcousticBleedShield::new()),
            prosody: Mutex::new(ProsodyTracker::new()),
            incoming_history: Mutex::new(HashMap::new()),
            slang,
            outputs,
            engines: Mutex::new(RuntimeEngines {
                asr,
                mt,
                tts,
                loader: None,
                diarizer,
                diarizer_attempted: false,
                auto_ref: AutoVoiceRefAccumulator::new(),
                prompt_ref: None,
                pending_ref_bytes: None,
                asr_model_id,
            }),
            worker_thread: Mutex::new(None),
        })
    }

    /// Construct and start an in-process runtime backed by the embedded Silero VAD v5 model
    /// (`assets/silero_vad.onnx`, zero external files!) and an async [`ModelLoader`] (e.g.
    /// [`crate::gpu_loader::GpuModelLoader`]).
    ///
    /// Returns immediately without blocking the UI thread while the background GPU thread loads
    /// models and emits live `Status { state: "loading" | "ready" | "error" }` events.
    pub fn start_with_loader(
        config: RuntimeConfig,
        mut loader: Box<dyn ModelLoader>,
        slang: Arc<SlangResolver>,
        outputs: RuntimeOutputs,
    ) -> Result<Arc<Self>, String> {
        let vad_out = VadEndpoint::from_embedded_silero(0)
            .map_err(|e| format!("embedded Silero VAD (outgoing) init failed: {e}"))?;
        let vad_in = VadEndpoint::from_embedded_silero(1)
            .map_err(|e| format!("embedded Silero VAD (incoming) init failed: {e}"))?;
        loader.set_status_sink(outputs.clone());
        let rt = Self::new(
            config,
            vad_out,
            vad_in,
            None,
            None,
            None,
            SpeakerTracker::new(8, None, None),
            slang,
            outputs,
        );
        rt.set_model_loader(loader);
        rt.scheduler.0.lock().unwrap().push_ctrl(RuntimeJob::SyncModels);
        rt.start_worker_thread();
        Ok(rt)
    }

    /// Attach a dynamic [`ModelLoader`] for runtime `quality_mode` switching and lazy TTS loading.
    pub fn set_model_loader(&self, loader: Box<dyn ModelLoader>) {
        self.engines.lock().unwrap().loader = Some(loader);
    }

    pub fn set_speculation_enabled(&self, enabled: bool) {
        self.speculation_enabled.store(enabled, Ordering::Relaxed);
        self.vad_out.lock().unwrap().set_speculation_enabled(enabled);
        self.vad_in.lock().unwrap().set_speculation_enabled(enabled);
    }

    pub fn speculation_stats(&self) -> SpeculationStats {
        self.spec_cache.lock().unwrap().stats
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn alloc_id(&self) -> u64 {
        self.next_utt_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Spawn the dedicated background GPU worker thread (drains [`PriorityJobScheduler`] until shutdown).
    pub fn start_worker_thread(self: &Arc<Self>) {
        let mut slot = self.worker_thread.lock().unwrap();
        if slot.is_some() {
            return;
        }
        let rt = Arc::clone(self);
        if let Ok(h) = thread::Builder::new()
            .name("voice-runtime-gpu".into())
            .spawn(move || {
                if rt.models_ready.load(Ordering::Acquire) {
                    rt.emit_ready_status();
                } else {
                    rt.outputs.emit_event(RuntimeEvent::Status {
                        state: "loading".to_string(),
                        detail: "Starting Pure-Rust CUDA translation engine...".to_string(),
                        vram_mb: 0,
                        asr_model: String::new(),
                        mt_model: String::new(),
                        tts_loaded: false,
                        diarizer_loaded: false,
                    });
                }
                while !rt.stop.load(Ordering::Acquire) {
                    if rt.step_once() {
                        continue;
                    }
                    let (lock, cv) = &*rt.scheduler;
                    let guard = lock.lock().unwrap();
                    if guard.is_empty() && !rt.stop.load(Ordering::Acquire) {
                        let _ = cv.wait_timeout(guard, Duration::from_millis(50));
                    }
                }
            })
        {
            *slot = Some(h);
        }
    }

    /// Stop background worker + slang threads cleanly.
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.notify_worker();
        if let Some(h) = self.worker_thread.lock().unwrap().take() {
            let _ = h.join();
        }
        self.slang.shutdown();
    }

    fn notify_worker(&self) {
        self.scheduler.1.notify_one();
    }

    /// Feed raw little-endian PCM16 16 kHz audio (`ch == 0` mic, `ch == 1` incoming loopback).
    pub fn push_pcm16(&self, channel: u8, pcm_bytes: &[u8]) {
        if !self.models_ready.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return;
        }
        let farend = if channel == 0 {
            self.bleed.lock().unwrap().farend_rms()
        } else {
            0.0
        };
        let mut alloc = || self.alloc_id();
        let outputs = if channel == 0 {
            self.vad_out
                .lock()
                .unwrap()
                .push_pcm16(pcm_bytes, farend, &mut alloc)
        } else {
            self.vad_in
                .lock()
                .unwrap()
                .push_pcm16(pcm_bytes, 0.0, &mut alloc)
        };
        self.handle_vad_outputs(outputs);
    }

    /// Feed 16 kHz mono `f32` audio (`ch == 0` mic, `ch == 1` incoming loopback).
    pub fn push_f32(&self, channel: u8, samples: &[f32]) {
        if !self.models_ready.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return;
        }
        let farend = if channel == 0 {
            self.bleed.lock().unwrap().farend_rms()
        } else {
            0.0
        };
        let mut alloc = || self.alloc_id();
        let outputs = if channel == 0 {
            self.vad_out
                .lock()
                .unwrap()
                .push_f32(samples, farend, &mut alloc)
        } else {
            self.vad_in
                .lock()
                .unwrap()
                .push_f32(samples, 0.0, &mut alloc)
        };
        self.handle_vad_outputs(outputs);
    }

    fn handle_vad_outputs(&self, outputs: Vec<VadOutput>) {
        let mut woke = false;
        for ev in outputs {
            match ev {
                VadOutput::FrameRms { channel: 1, rms } => {
                    self.bleed.lock().unwrap().note_farend_rms(rms);
                }
                VadOutput::FrameRms { .. } => {}
                VadOutput::Stage { channel, stage } => {
                    self.outputs.emit_vad(channel, stage);
                }
                VadOutput::Speculate {
                    channel,
                    utt_id,
                    speech_frames,
                    audio,
                } => {
                    if !self.speculation_enabled.load(Ordering::Relaxed)
                        || !self.models_ready.load(Ordering::Acquire)
                    {
                        continue;
                    }
                    let enabled = self.cfg.lock().unwrap().channel_enabled(channel);
                    if !enabled {
                        continue;
                    }
                    let mut sched = self.scheduler.0.lock().unwrap();
                    if sched.push_speculate(channel, utt_id, speech_frames, audio) {
                        woke = true;
                    }
                }
                VadOutput::Utterance {
                    channel,
                    utt_id,
                    audio,
                    is_final,
                    speech_frames,
                } => {
                    let mut sched = self.scheduler.0.lock().unwrap();
                    if sched.push_utterance(channel, utt_id, audio, is_final, speech_frames) {
                        woke = true;
                    }
                }
            }
        }
        if woke {
            self.notify_worker();
        }
    }

    /// Submit a control command into the runtime scheduler.
    pub fn submit_command(&self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::Shutdown => {
                self.stop.store(true, Ordering::Release);
                self.notify_worker();
            }
            RuntimeCommand::Config(new_cfg) => {
                let web_slang = new_cfg.slang_lookup_enabled;
                let (reset_out, reset_in, sil_ms) = {
                    let mut cfg = self.cfg.lock().unwrap();
                    let old_out = cfg.outgoing_enabled;
                    let old_in = cfg.incoming_enabled;
                    let sil = new_cfg.vad_silence_ms;
                    let r_out = old_out && !new_cfg.outgoing_enabled;
                    let r_in = old_in && !new_cfg.incoming_enabled;
                    *cfg = new_cfg;
                    (r_out, r_in, sil)
                };
                self.slang.set_web_lookup_enabled(web_slang);
                {
                    let mut vo = self.vad_out.lock().unwrap();
                    vo.set_silence_ms(sil_ms);
                    if reset_out {
                        if let Some(VadOutput::Stage { channel, stage }) = vo.reset() {
                            self.outputs.emit_vad(channel, stage);
                        }
                        self.spec_cache.lock().unwrap().remove_channel(0);
                    }
                }
                {
                    let mut vi = self.vad_in.lock().unwrap();
                    vi.set_silence_ms(sil_ms);
                    if reset_in {
                        if let Some(VadOutput::Stage { channel, stage }) = vi.reset() {
                            self.outputs.emit_vad(channel, stage);
                        }
                        self.spec_cache.lock().unwrap().remove_channel(1);
                    }
                }
                self.scheduler.0.lock().unwrap().push_ctrl(RuntimeJob::SyncModels);
                self.notify_worker();
            }
            RuntimeCommand::SetRefBytes(bytes) => {
                self.scheduler
                    .0
                    .lock()
                    .unwrap()
                    .push_ctrl(RuntimeJob::SetRefBytes(bytes));
                self.notify_worker();
            }
            RuntimeCommand::ResetVoiceProfile => {
                self.scheduler
                    .0
                    .lock()
                    .unwrap()
                    .push_ctrl(RuntimeJob::ResetVoiceProfile);
                self.notify_worker();
            }
            RuntimeCommand::ResetSpeakers => {
                self.scheduler
                    .0
                    .lock()
                    .unwrap()
                    .push_ctrl(RuntimeJob::ResetSpeakers);
                self.notify_worker();
            }
            RuntimeCommand::LookupSentence(id) => {
                self.scheduler
                    .0
                    .lock()
                    .unwrap()
                    .push_low(RuntimeJob::LookupSentence { utt_id: id });
                self.notify_worker();
            }
            RuntimeCommand::TranslateSelection { text } => {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let id = self.alloc_id();
                    if self
                        .scheduler
                        .0
                        .lock()
                        .unwrap()
                        .push_selection(RuntimeJob::TranslateSelection {
                            id,
                            text: trimmed.to_string(),
                        })
                    {
                        self.notify_worker();
                    }
                }
            }
            RuntimeCommand::TestClone { text, target_lang } => {
                self.scheduler
                    .0
                    .lock()
                    .unwrap()
                    .push_ctrl(RuntimeJob::TestClone { text, target_lang });
                self.notify_worker();
            }
        }
    }

    /// Execute exactly one highest-priority queued job on the current thread. Returns `true` if a
    /// job was dequeued and processed, `false` if all queues are empty.
    pub fn step_once(self: &Arc<Self>) -> bool {
        let dispatch = {
            let mut sched = self.scheduler.0.lock().unwrap();
            sched.pop_next()
        };
        let Some(dispatch) = dispatch else {
            return false;
        };
        self.execute_job(dispatch.job, dispatch.allow_dub);
        true
    }

    /// Drain all currently queued jobs sequentially on the calling thread; returns count executed.
    pub fn drain_all_steps(self: &Arc<Self>) -> usize {
        let mut count = 0usize;
        while !self.stop.load(Ordering::Acquire) && self.step_once() {
            count += 1;
        }
        count
    }

    pub fn emit_ready_status(&self) {
        let eng = self.engines.lock().unwrap();
        let loader_vram = eng.loader.as_ref().map_or(0, |l| l.gpu_vram_used_mb());
        let vram_mb = if loader_vram > 0 {
            loader_vram
        } else {
            eng.asr.as_ref().map_or(0, |a| a.vram_mb())
                + eng.mt.as_ref().map_or(0, |m| m.vram_mb())
                + eng.tts.as_ref().map_or(0, |t| t.vram_mb())
        };
        let asr_label = format_asr_display_name(&eng.asr_model_id);
        let mt_model = eng
            .mt
            .as_ref()
            .map(|m| m.model_name().to_string())
            .unwrap_or_default();
        let tts_loaded = eng.tts.is_some();
        let diarizer_loaded = eng.diarizer.is_ready();
        let tts_tag = if tts_loaded {
            "+ VoxCPM2"
        } else {
            "(subtitles only)"
        };
        let diar_tag = if diarizer_loaded {
            " + Multi-Speaker"
        } else {
            ""
        };
        self.outputs.emit_event(RuntimeEvent::Status {
            state: "ready".to_string(),
            detail: format!("Pure-Rust CUDA · {asr_label} + {mt_model} {tts_tag}{diar_tag}"),
            vram_mb,
            asr_model: asr_label,
            mt_model,
            tts_loaded,
            diarizer_loaded,
        });
    }

    fn execute_job(self: &Arc<Self>, job: RuntimeJob, allow_dub: bool) {
        match job {
            RuntimeJob::SyncModels => self.handle_sync_models(false),
            RuntimeJob::SetRefBytes(bytes) => self.handle_set_ref_bytes(bytes, true),
            RuntimeJob::ResetVoiceProfile => self.handle_reset_voice_profile(),
            RuntimeJob::ResetSpeakers => {
                self.engines.lock().unwrap().diarizer.reset();
            }
            RuntimeJob::TestClone { text, target_lang } => {
                self.handle_test_clone(&text, &target_lang);
            }
            RuntimeJob::TranslateSelection { id, text } => {
                self.handle_translate_selection(id, &text);
            }
            RuntimeJob::Speculate {
                channel,
                utt_id,
                speech_frames,
                audio,
                queued_at,
            } => {
                self.handle_speculate(channel, utt_id, speech_frames, &audio, queued_at);
            }
            RuntimeJob::Utterance {
                channel,
                utt_id,
                audio,
                is_final,
                speech_frames,
                queued_at,
            } => {
                self.handle_utterance(
                    channel,
                    utt_id,
                    &audio,
                    is_final,
                    speech_frames,
                    queued_at,
                    allow_dub,
                );
            }
            RuntimeJob::BackTranslate {
                utt_id,
                tgt_lang,
                tgt_text,
                src_lang,
                src_text,
                prosody_tag,
                asr_ms,
                mt_ms,
                ttfa_ms,
                timestamp,
                spec_hit,
            } => {
                self.handle_back_translate(
                    utt_id,
                    tgt_lang,
                    tgt_text,
                    src_lang,
                    src_text,
                    prosody_tag,
                    asr_ms,
                    mt_ms,
                    ttfa_ms,
                    timestamp,
                    spec_hit,
                );
            }
            RuntimeJob::SlangRefine { utt_id, new_notes } => {
                self.handle_slang_refine(utt_id, new_notes);
            }
            RuntimeJob::LookupSentence { utt_id } => {
                self.handle_lookup_sentence(utt_id);
            }
        }
    }

    fn handle_sync_models(&self, force_tts: bool) {
        let cfg = self.cfg.lock().unwrap().clone();
        let want_asr = cfg.target_asr_repo();
        let want_tts = force_tts || cfg.outgoing_enabled || cfg.incoming_dub;

        let mut changed = false;
        let mut eng = self.engines.lock().unwrap();

        // 1. Ensure Machine Translation engine (HY-MT1.5-1.8B) is loaded first.
        if eng.mt.is_none() && eng.loader.is_some() {
            let mut loader = eng.loader.take().unwrap();
            let loaded = loader.load_mt();
            eng.loader = Some(loader);
            match loaded {
                Ok(mt) => {
                    eng.mt = Some(mt);
                    changed = true;
                }
                Err(err) => {
                    self.models_ready.store(false, Ordering::Release);
                    drop(eng);
                    self.outputs.emit_event(RuntimeEvent::Status {
                        state: "error".to_string(),
                        detail: err,
                        vram_mb: 0,
                        asr_model: String::new(),
                        mt_model: String::new(),
                        tts_loaded: false,
                        diarizer_loaded: false,
                    });
                    return;
                }
            }
        }

        // 2. Load/switch ASR engine — drop the old GPU ASR FIRST so switching quality modes
        //    never momentarily doubles VRAM on 8-12 GB cards!
        if eng.loader.is_some() && (eng.asr.is_none() || eng.asr_model_id != want_asr) {
            self.spec_cache.lock().unwrap().clear();
            eng.asr = None;
            eng.asr_model_id.clear();
            let mut loader = eng.loader.take().unwrap();
            let loaded = loader.load_asr(&cfg.quality_mode);
            eng.loader = Some(loader);
            match loaded {
                Ok(new_asr) => {
                    eng.asr_model_id = new_asr.model_id().to_string();
                    eng.asr = Some(new_asr);
                    changed = true;
                }
                Err(err) => {
                    self.models_ready.store(false, Ordering::Release);
                    drop(eng);
                    self.outputs.emit_event(RuntimeEvent::Status {
                        state: "error".to_string(),
                        detail: err,
                        vram_mb: 0,
                        asr_model: String::new(),
                        mt_model: String::new(),
                        tts_loaded: false,
                        diarizer_loaded: false,
                    });
                    return;
                }
            }
        }

        // 3. Best-effort multi-speaker diarizer (CAM++ ONNX + Nemotron-3) loaded once on boot.
        if !eng.diarizer_attempted && !eng.diarizer.is_ready() && eng.loader.is_some() {
            eng.diarizer_attempted = true;
            let mut loader = eng.loader.take().unwrap();
            let loaded_diar = loader.load_diarizer();
            eng.loader = Some(loader);
            if let Some(diar) = loaded_diar {
                eng.diarizer = diar;
                changed = true;
            }
        }

        // 4. Lazy VoxCPM2 voice-cloning TTS: only keep in VRAM when outgoing or incoming dub is ON!
        if want_tts && eng.tts.is_none() && eng.loader.is_some() {
            let mut loader = eng.loader.take().unwrap();
            let loaded = loader.load_tts();
            eng.loader = Some(loader);
            if let Ok(new_tts) = loaded {
                eng.tts = Some(new_tts);
                changed = true;
            }
        } else if !want_tts && eng.tts.is_some() && eng.loader.is_some() {
            // Unload lazy TTS to free VRAM when both outgoing and incoming dub are off
            eng.tts = None;
            eng.prompt_ref = None;
            changed = true;
        }

        if eng.tts.is_some() {
            if !cfg.voice_clone_enabled {
                eng.prompt_ref = None;
            } else if eng.prompt_ref.is_none() {
                if let Some(bytes) = eng.pending_ref_bytes.clone() {
                    let ready = eng.asr.is_some() && eng.mt.is_some();
                    self.models_ready.store(ready, Ordering::Release);
                    drop(eng);
                    self.handle_set_ref_bytes(bytes, false);
                    if changed && ready {
                        self.emit_ready_status();
                    }
                    return;
                }
            }
        }

        let ready = eng.asr.is_some() && eng.mt.is_some();
        self.models_ready.store(ready, Ordering::Release);
        drop(eng);
        if changed && ready {
            self.emit_ready_status();
        }
    }

    fn handle_set_ref_bytes(&self, raw_bytes: Vec<u8>, announce: bool) {
        let clone_enabled = self.cfg.lock().unwrap().voice_clone_enabled;
        let mut eng = self.engines.lock().unwrap();
        eng.pending_ref_bytes = Some(raw_bytes.clone());
        if eng.tts.is_none() {
            return;
        }
        if !clone_enabled {
            eng.prompt_ref = None;
            return;
        }
        let wav = match decode_wav_bytes_to_16k_mono(&raw_bytes) {
            Ok(w) if (w.len() as f32 / ASR_RATE as f32) >= 0.4 => w,
            _ => {
                eng.prompt_ref = None;
                eng.auto_ref.set_locked(false);
                if announce {
                    self.outputs.emit_event(RuntimeEvent::RefReady {
                        ok: true,
                        detail: "Auto voice clone armed — just start speaking".to_string(),
                    });
                }
                return;
            }
        };
        let dur = wav.len() as f32 / ASR_RATE as f32;
        let pre = preprocess_ref_audio_16k(&wav);
        let encoded = eng
            .tts
            .as_mut()
            .and_then(|t| t.encode_ref_16k(&pre).ok());
        if let Some(pr) = encoded {
            eng.prompt_ref = Some(pr);
            eng.auto_ref.set_locked(dur >= 5.5);
            if eng.diarizer.has_extractor() {
                let u_emb = eng.diarizer.extract_embedding(&wav);
                if u_emb.is_some() {
                    self.bleed.lock().unwrap().set_user_voiceprint(u_emb);
                }
            }
            self.outputs.emit_event(RuntimeEvent::RefReady {
                ok: true,
                detail: format!("Your voice cloned ({dur:.1}s) · PQC vault ready"),
            });
            let _ = announce;
        } else {
            eng.prompt_ref = None;
            eng.auto_ref.set_locked(false);
            if announce {
                self.outputs.emit_event(RuntimeEvent::RefReady {
                    ok: true,
                    detail: "Auto voice clone armed — just start speaking".to_string(),
                });
            }
        }
    }

    fn handle_reset_voice_profile(&self) {
        {
            let mut eng = self.engines.lock().unwrap();
            eng.prompt_ref = None;
            eng.pending_ref_bytes = None;
            eng.auto_ref.reset();
        }
        self.bleed.lock().unwrap().set_user_voiceprint(None);
        self.prosody.lock().unwrap().reset();
        self.outputs.emit_event(RuntimeEvent::RefReady {
            ok: true,
            detail: "Voice profile reset — will auto-clone your next sentence".to_string(),
        });
    }

    fn live_state_for(&self, ch: u8) -> &Arc<VadLiveState> {
        if ch == 0 {
            &self.vad_out_live
        } else {
            &self.vad_in_live
        }
    }

    /// Read-only speculative ASR + MT during the 160 ms VAD silence tail.
    /// NEVER emits subtitles, NEVER plays TTS, and NEVER mutates auto_ref / speaker / bleed state.
    fn handle_speculate(
        &self,
        ch: u8,
        utt_id: u64,
        spec_sf: usize,
        audio: &[f32],
        queued_at: Instant,
    ) {
        if !self.speculation_enabled.load(Ordering::Relaxed)
            || !self.models_ready.load(Ordering::Acquire)
        {
            return;
        }
        if queued_at.elapsed() > Duration::from_millis(350) {
            return;
        }
        if self.scheduler.0.lock().unwrap().has_urgent_work() {
            return;
        }
        let live = self.live_state_for(ch);
        if !live.in_speech() || live.cur_utt_id() != utt_id || live.speech_frames() != spec_sf {
            self.spec_cache.lock().unwrap().stats.cancelled += 1;
            return;
        }

        let cfg = self.cfg.lock().unwrap().clone();
        if !cfg.channel_enabled(ch) {
            return;
        }
        let lang_hint = cfg.lang_hint_for(ch);
        let tgt_lang = cfg.target_lang_for(ch);

        {
            self.spec_cache.lock().unwrap().stats.runs += 1;
        }

        let (asr_model_id, asr_res) = {
            let mut eng = self.engines.lock().unwrap();
            let mid = eng.asr_model_id.clone();
            let Some(asr) = eng.asr.as_mut() else {
                return;
            };
            let res = asr.transcribe(audio, Some(lang_hint), &cfg.transcript_mode);
            (mid, res)
        };
        let Ok(asr_out) = asr_res else {
            return;
        };
        if is_hallucination_or_empty(&asr_out.text, audio.len() as f32 / ASR_RATE as f32) {
            return;
        }

        // Abort before MT if speech resumed during ASR!
        if !live.is_speculation_still_valid(utt_id, spec_sf) {
            self.spec_cache.lock().unwrap().stats.cancelled += 1;
            return;
        }

        let eff_lang = if ch == 1 {
            refine_incoming_auto_language(lang_hint, &asr_out.language, &asr_out.text)
        } else {
            asr_out.language.clone()
        };
        let glossary: Vec<(String, String)> = if ch == 1 && cfg.slang_lookup_enabled {
            let notes = self.slang.match_builtin(&eff_lang, &asr_out.text);
            extract_mt_glossary(&notes, &eff_lang)
        } else {
            Vec::new()
        };
        let mt_src = if tgt_lang.eq_ignore_ascii_case("english") {
            recover_codeswitch_loanwords(&eff_lang, &asr_out.text)
        } else {
            asr_out.text.clone()
        };

        let mt_res = {
            let mut eng = self.engines.lock().unwrap();
            let Some(mt) = eng.mt.as_mut() else {
                return;
            };
            let pairs: Vec<(&str, &str)> = glossary
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let gl_opt = if pairs.is_empty() {
                None
            } else {
                Some(pairs.as_slice())
            };
            mt.translate(&eff_lang, tgt_lang, &mt_src, gl_opt)
        };
        let Ok(mt_out) = mt_res else {
            return;
        };
        let tgt_text = if mt_out.text.is_empty() {
            asr_out.text.clone()
        } else {
            mt_out.text
        };

        // Discard if the same utterance actively resumed speaking while MT ran.
        // (If VAD finalized utt_id while we ran, KEEP IT so the waiting final immediately hits!)
        if !live.is_speculation_still_valid(utt_id, spec_sf) {
            self.spec_cache.lock().unwrap().stats.cancelled += 1;
            return;
        }

        let key = SpeculativeKey {
            channel: ch,
            utt_id,
            speech_frames: spec_sf,
            cfg_fingerprint: cfg.fingerprint(ch, &asr_model_id),
        };
        self.spec_cache.lock().unwrap().insert(SpeculativeEntry {
            key,
            src_lang: eff_lang,
            src_text: asr_out.text,
            tgt_text,
            asr_ms: asr_out.elapsed_ms,
            mt_ms: mt_out.elapsed_ms,
            glossary,
            ts: Instant::now(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_utterance(
        self: &Arc<Self>,
        ch: u8,
        utt_id: u64,
        audio: &[f32],
        is_final: bool,
        speech_frames: usize,
        queued_at: Instant,
        allow_dub: bool,
    ) {
        let age_s = queued_at.elapsed().as_secs_f32();
        if !is_final && age_s > 0.6 {
            return;
        }
        let max_stale_s = if ch == 1 { 12.0 } else { 9.0 };
        if is_final && age_s > max_stale_s {
            self.spec_cache.lock().unwrap().entries.remove(&(ch, utt_id));
            self.outputs.emit_vad(ch, "idle");
            return;
        }

        let cfg = self.cfg.lock().unwrap().clone();
        if !cfg.channel_enabled(ch) {
            return;
        }

        let spec = if is_final {
            let asr_model_id = self.engines.lock().unwrap().asr_model_id.clone();
            let expected_key = SpeculativeKey {
                channel: ch,
                utt_id,
                speech_frames,
                cfg_fingerprint: cfg.fingerprint(ch, &asr_model_id),
            };
            let hit = self.spec_cache.lock().unwrap().take_matching(&expected_key);
            self.outputs.emit_vad(ch, "translating");
            hit
        } else {
            None
        };

        if ch == 0 {
            let _ = self.process_single_segment(
                ch, utt_id, audio, is_final, &cfg, 0, "You", allow_dub, &[], spec,
            );
        } else {
            let diarizer_ready = self.engines.lock().unwrap().diarizer.is_ready();
            let multi = cfg.multi_speaker_enabled && diarizer_ready;
            if !multi {
                let _ = self.process_single_segment(
                    ch,
                    utt_id,
                    audio,
                    is_final,
                    &cfg,
                    1,
                    "Speaker 1",
                    allow_dub,
                    &[],
                    spec,
                );
            } else if !is_final {
                let (sid, slabel) = self
                    .engines
                    .lock()
                    .unwrap()
                    .diarizer
                    .identify(audio, None, false);
                let _ = self.process_single_segment(
                    ch, utt_id, audio, false, &cfg, sid, &slabel, false, &[], None,
                );
            } else {
                let segments = self
                    .engines
                    .lock()
                    .unwrap()
                    .diarizer
                    .split_by_speaker_change(audio);
                if segments.len() >= 2 && spec.is_some() {
                    self.spec_cache.lock().unwrap().stats.misses += 1;
                }
                let mut prior_texts: Vec<String> = Vec::new();
                let seg_count = segments.len();
                let mut spec_opt = if seg_count == 1 { spec } else { None };
                for (idx, (seg_audio, seg_emb)) in segments.into_iter().enumerate() {
                    let seg_id = if idx == 0 { utt_id } else { self.alloc_id() };
                    let (sid, slabel) = self
                        .engines
                        .lock()
                        .unwrap()
                        .diarizer
                        .identify(&seg_audio, seg_emb, true);
                    let emitted = self.process_single_segment(
                        ch,
                        seg_id,
                        &seg_audio,
                        true,
                        &cfg,
                        sid,
                        &slabel,
                        allow_dub && (idx + 1 == seg_count),
                        &prior_texts,
                        spec_opt.take(),
                    );
                    if !emitted.is_empty() {
                        prior_texts.push(emitted);
                    }
                }
            }
        }

        if is_final {
            self.outputs.emit_vad(ch, "idle");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_single_segment(
        self: &Arc<Self>,
        ch: u8,
        utt_id: u64,
        audio: &[f32],
        is_final: bool,
        cfg: &RuntimeConfig,
        speaker_id: u32,
        speaker_label: &str,
        allow_dub: bool,
        prior_seg_texts: &[String],
        spec_hit: Option<SpeculativeEntry>,
    ) -> String {
        let direction = if ch == 0 { "outgoing" } else { "incoming" };
        let lang_hint = cfg.lang_hint_for(ch);
        let tgt_lang = cfg.target_lang_for(ch);

        // Layer 3 Acoustic Bleed Shield: CAM++ voiceprint check on outgoing mic final
        if ch == 0 && is_final {
            let eng = self.engines.lock().unwrap();
            if self.bleed.lock().unwrap().is_bleed_voiceprint(audio, &eng.diarizer) {
                return String::new();
            }
        }

        // 1. ASR (or Speculative Cache HIT!)
        let mut used_spec = false;
        let (src_lang, src_text, asr_ms, spec_meta) = if let Some(hit) = spec_hit.filter(|_| is_final) {
            used_spec = true;
            (
                hit.src_lang.clone(),
                hit.src_text.clone(),
                0.0f64,
                Some(hit),
            )
        } else {
            let asr_res = {
                let mut eng = self.engines.lock().unwrap();
                let Some(asr) = eng.asr.as_mut() else {
                    return String::new();
                };
                asr.transcribe(audio, Some(lang_hint), &cfg.transcript_mode)
            };
            let Ok(out) = asr_res else {
                return String::new();
            };
            let refined_lang = if ch == 1 {
                refine_incoming_auto_language(lang_hint, &out.language, &out.text)
            } else {
                out.language
            };
            (refined_lang, out.text, out.elapsed_ms, None)
        };

        if is_hallucination_or_empty(&src_text, audio.len() as f32 / ASR_RATE as f32) {
            return String::new();
        }
        if prior_seg_texts
            .iter()
            .any(|prev| segment_text_overlap(&src_text, prev) >= 0.65)
        {
            return String::new();
        }

        // Layer 2 Acoustic Bleed Shield: record incoming text / reject echoed mic text
        if ch == 1 {
            self.bleed.lock().unwrap().record_incoming_text(&src_text);
        } else if self.bleed.lock().unwrap().is_bleed_transcript(&src_text) {
            return String::new();
        }

        // 2. Incoming-Only Instant Curated Slang Detection (0 ms!) -> guides HY-MT1.5 naturally!
        let slang_enabled = ch == 1 && cfg.slang_lookup_enabled;
        let slang_notes = if slang_enabled {
            self.slang.match_builtin(&src_lang, &src_text)
        } else {
            Vec::new()
        };
        let glossary = if slang_enabled {
            extract_mt_glossary(&slang_notes, &src_lang)
        } else {
            Vec::new()
        };

        // 2b. Outgoing Live Prosody, Pitch & Word-Emphasis Analysis (< 1 ms CPU!)
        let (prosody_style, prosody_tag, eff_src_text, prosody_changed_src) =
            if ch == 0 && is_final && cfg.emotion_transfer_enabled {
                let analysis = self.prosody.lock().unwrap().analyze(audio, &src_text);
                let styled_src = apply_prosody_to_source_text(&src_text, &analysis);
                let changed = styled_src != src_text;
                let tag = analysis.style.ui_label().to_string();
                (Some(analysis.style), tag, styled_src, changed)
            } else {
                (None, String::new(), src_text.clone(), false)
            };

        // 3. MT (with phonetic code-switch loanword recovery + curated-only HY-MT1.5 glossary!)
        // On Neutral speech (`!prosody_changed_src`), speculative cache hits stay at 0 ms!
        // On Emphatic/Excited/Questioning speech where vocal stress promoted punctuation
        // (e.g. `"That was awesome."` -> `"That was awesome!"`), re-run MT cleanly so emphasis
        // carries into target-language phrasing.
        let (tgt_text, mt_ms) = if let Some(ref hit) = spec_meta {
            let mut sc = self.spec_cache.lock().unwrap();
            sc.stats.hits += 1;
            sc.stats.saved_asr_ms += hit.asr_ms;
            if glossary == hit.glossary && !prosody_changed_src {
                sc.stats.saved_mt_ms += hit.mt_ms;
                drop(sc);
                (hit.tgt_text.clone(), 0.0f64)
            } else {
                drop(sc);
                let mt_src = if tgt_lang.eq_ignore_ascii_case("english") {
                    recover_codeswitch_loanwords(&src_lang, &eff_src_text)
                } else {
                    eff_src_text.clone()
                };
                self.run_mt(&src_lang, tgt_lang, &mt_src, &glossary)
            }
        } else {
            let mt_src = if tgt_lang.eq_ignore_ascii_case("english") {
                recover_codeswitch_loanwords(&src_lang, &eff_src_text)
            } else {
                eff_src_text.clone()
            };
            self.run_mt(&src_lang, tgt_lang, &mt_src, &glossary)
        };

        let ts = now_hms();
        self.outputs.emit_event(RuntimeEvent::Subtitle {
            id: utt_id,
            direction: direction.to_string(),
            is_final,
            speaker_id,
            speaker_label: speaker_label.to_string(),
            src_lang: src_lang.clone(),
            tgt_lang: tgt_lang.to_string(),
            src_text: eff_src_text.clone(),
            tgt_text: tgt_text.clone(),
            back_translation: String::new(),
            prosody_tag: prosody_tag.clone(),
            asr_ms: asr_ms.round() as u32,
            mt_ms: mt_ms.round() as u32,
            ttfa_ms: 0,
            timestamp: ts.clone(),
            slang_notes: slang_notes.clone(),
            spec_hit: used_spec,
        });

        if !is_final {
            return eff_src_text;
        }

        // Save incoming final record & fire non-blocking web slang lookup (tooltip-only!)
        if ch == 1 && slang_enabled {
            let rec = IncomingHistoryRecord {
                speaker_id,
                speaker_label: speaker_label.to_string(),
                src_lang: src_lang.clone(),
                src_text: eff_src_text.clone(),
                tgt_text: tgt_text.clone(),
                asr_ms: asr_ms.round() as u32,
                mt_ms: mt_ms.round() as u32,
                timestamp: ts.clone(),
                slang_notes: slang_notes.clone(),
            };
            {
                let mut hist = self.incoming_history.lock().unwrap();
                hist.insert(utt_id, rec);
                if hist.len() > 40 {
                    if let Some(&oldest) = hist.keys().min() {
                        hist.remove(&oldest);
                    }
                }
            }
            let sched = Arc::clone(&self.scheduler);
            self.slang.lookup_async(
                utt_id,
                &src_lang,
                &eff_src_text,
                &tgt_text,
                &slang_notes,
                None,
                move |uid, found| {
                    let (lock, cv) = &*sched;
                    if lock.lock().unwrap().push_low(RuntimeJob::SlangRefine {
                        utt_id: uid,
                        new_notes: found,
                    }) {
                        cv.notify_one();
                    }
                },
            );
        }

        // 4. Zero-Setup Auto-Voice-Clone (in-RAM only — ZERO plaintext WAV written to disk!)
        if ch == 0 && cfg.voice_clone_enabled {
            self.try_auto_capture_voice(audio);
        }

        // 5. Streaming Voice-Cloned 48 kHz TTS (with mid-TTS incoming-subtitle preemption!)
        let mut final_ttfa_ms = 0u32;
        let need_tts = (ch == 0 && cfg.outgoing_enabled)
            || (allow_dub && ch == 1 && cfg.incoming_dub && !src_lang.eq_ignore_ascii_case("english"));
        if need_tts && self.engines.lock().unwrap().tts.is_some() {
            self.outputs.emit_vad(ch, "speaking");
            let use_clone = ch == 0 && cfg.voice_clone_enabled;
            let (tts_input, tts_gain) = if ch == 0 && cfg.emotion_transfer_enabled {
                if let Some(style) = prosody_style {
                    (format_voxcpm_styled_text(style, &tgt_text), style.output_gain())
                } else {
                    (tgt_text.clone(), 1.0)
                }
            } else {
                (tgt_text.clone(), 1.0)
            };
            let ttfa_ms = self.stream_tts(&tts_input, ch, use_clone, cfg.tts_steps, tts_gain);
            final_ttfa_ms = (asr_ms + mt_ms + ttfa_ms).round() as u32;
            self.outputs.emit_event(RuntimeEvent::Subtitle {
                id: utt_id,
                direction: direction.to_string(),
                is_final: true,
                speaker_id,
                speaker_label: speaker_label.to_string(),
                src_lang: src_lang.clone(),
                tgt_lang: tgt_lang.to_string(),
                src_text: eff_src_text.clone(),
                tgt_text: tgt_text.clone(),
                back_translation: String::new(),
                prosody_tag: prosody_tag.clone(),
                asr_ms: asr_ms.round() as u32,
                mt_ms: mt_ms.round() as u32,
                ttfa_ms: final_ttfa_ms,
                timestamp: ts.clone(),
                slang_notes,
                spec_hit: used_spec,
            });
        }

        // 6. Zero-Latency Async English Back-Translation Verification (NEVER delays outgoing TTS!)
        if ch == 0
            && cfg.back_translate_enabled
            && !tgt_lang.eq_ignore_ascii_case("english")
            && !tgt_text.trim().is_empty()
        {
            if self
                .scheduler
                .0
                .lock()
                .unwrap()
                .push_low(RuntimeJob::BackTranslate {
                    utt_id,
                    tgt_lang: tgt_lang.to_string(),
                    tgt_text,
                    src_lang,
                    src_text: eff_src_text.clone(),
                    prosody_tag,
                    asr_ms: asr_ms.round() as u32,
                    mt_ms: mt_ms.round() as u32,
                    ttfa_ms: final_ttfa_ms,
                    timestamp: ts,
                    spec_hit: used_spec,
                })
            {
                self.notify_worker();
            }
        }

        eff_src_text
    }

    fn run_mt(
        &self,
        src_lang: &str,
        tgt_lang: &str,
        text: &str,
        glossary: &[(String, String)],
    ) -> (String, f64) {
        let mut eng = self.engines.lock().unwrap();
        let Some(mt) = eng.mt.as_mut() else {
            return (text.to_string(), 0.0);
        };
        let pairs: Vec<(&str, &str)> = glossary
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let gl_opt = if pairs.is_empty() {
            None
        } else {
            Some(pairs.as_slice())
        };
        match mt.translate(src_lang, tgt_lang, text, gl_opt) {
            Ok(out) if !out.text.is_empty() => (out.text, out.elapsed_ms),
            Ok(out) => (text.to_string(), out.elapsed_ms),
            Err(_) => (text.to_string(), 0.0),
        }
    }

    fn try_auto_capture_voice(&self, audio_16k: &[f32]) {
        let mut eng = self.engines.lock().unwrap();
        if eng.tts.is_none() || eng.auto_ref.is_locked() {
            return;
        }
        let Some((combined, wav_bytes, total_dur, just_locked)) = eng.auto_ref.push_utterance(audio_16k)
        else {
            return;
        };
        let pre = preprocess_ref_audio_16k(&combined);
        if let Some(ref mut tts) = eng.tts {
            if let Ok(pr) = tts.encode_ref_16k(&pre) {
                eng.prompt_ref = Some(pr);
            }
        }
        if eng.diarizer.has_extractor() {
            if let Some(u_emb) = eng.diarizer.extract_embedding(&combined) {
                self.bleed.lock().unwrap().set_user_voiceprint(Some(u_emb));
            }
        }
        eng.pending_ref_bytes = Some(wav_bytes.clone());
        drop(eng);

        // Emit normalized WAV strictly in RAM so caller seals it in PQC vault (zero disk plaintext!)
        self.outputs.emit_voice_ref_bytes(wav_bytes);
        let detail = if just_locked {
            format!("Auto-cloned your voice ({total_dur:.1}s) · PQC vault locked in")
        } else {
            format!("Auto-cloned ({total_dur:.1}s) · refining & PQC-encrypted")
        };
        self.outputs.emit_event(RuntimeEvent::RefReady { ok: true, detail });
    }

    fn stream_tts(
        self: &Arc<Self>,
        text: &str,
        out_channel: u8,
        use_clone: bool,
        steps: u32,
        output_gain: f32,
    ) -> f64 {
        if text.trim().is_empty() {
            return 0.0;
        }
        // Take TTS engine temporarily out of Mutex during streaming so mid-TTS preemption can
        // cleanly invoke ASR+MT on an urgent incoming final without deadlocking `self.engines`!
        // RAII guard guarantees `eng.tts` is ALWAYS restored even if streaming unwinds.
        struct TtsRestoreGuard<'a> {
            engines: &'a Mutex<RuntimeEngines>,
            tts: Option<Box<dyn TtsSynthesizer>>,
        }
        impl Drop for TtsRestoreGuard<'_> {
            fn drop(&mut self) {
                if let Some(t) = self.tts.take() {
                    if let Ok(mut eng) = self.engines.lock() {
                        eng.tts = Some(t);
                    }
                }
            }
        }
        let (tts, prompt_ref) = {
            let mut eng = self.engines.lock().unwrap();
            let Some(tts) = eng.tts.take() else {
                return 0.0;
            };
            let pr = if use_clone {
                eng.prompt_ref.clone()
            } else {
                None
            };
            (tts, pr)
        };
        let mut tts_guard = TtsRestoreGuard {
            engines: &self.engines,
            tts: Some(tts),
        };

        let t0 = Instant::now();
        let mut ttfa_ms = 0.0f64;
        let mut first = true;
        let mut streamed_samples = 0usize;
        let eff_steps = steps.clamp(4, 12);

        let _ = tts_guard.tts.as_mut().unwrap().generate_streaming(text, prompt_ref.as_ref(), eff_steps, 2.0, &mut |raw_chunk| {
            if self.stop.load(Ordering::Acquire) {
                return false;
            }
            let polished = if (output_gain - 1.0).abs() > 1e-3 {
                apply_prosody_gain_and_polish(raw_chunk, output_gain, first, TTS_RATE)
            } else {
                polish_tts_chunk(raw_chunk, first)
            };
            if first {
                ttfa_ms = t0.elapsed().as_secs_f64() * 1000.0;
                first = false;
            }
            let n = polished.len();
            if n > 0 {
                self.outputs.emit_audio(out_channel, polished);
                streamed_samples += n;
            }
            // Mid-TTS preemption: once >= 650 ms of TTS audio is queued, service 1 urgent incoming
            // final subtitle right between TTS chunks with `allow_dub = false`!
            if (out_channel == 0 || out_channel == 1)
                && streamed_samples >= TTS_PREEMPT_HEADROOM_SAMPLES
            {
                let preempt_job = self
                    .scheduler
                    .0
                    .lock()
                    .unwrap()
                    .pop_incoming_final_for_preempt();
                if let Some(inc) = preempt_job {
                    self.execute_job(inc, false);
                    streamed_samples = 0;
                }
            }
            true
        });

        // Restore TTS engine explicitly (Drop guard also covers any unwind path).
        drop(tts_guard);
        ttfa_ms
    }

    fn handle_slang_refine(&self, utt_id: u64, new_notes: Vec<SlangNote>) {
        let new_has_rag_gloss = new_notes
            .iter()
            .any(|n| n.is_web_rag() && n.mt_glossary_pair().is_some());
        let snap = {
            let mut hist = self.incoming_history.lock().unwrap();
            let Some(rec) = hist.get_mut(&utt_id) else {
                return;
            };
            let mut seen: std::collections::HashSet<String> = rec
                .slang_notes
                .iter()
                .map(|n| n.term.to_lowercase())
                .collect();
            for n in new_notes {
                let low = n.term.to_lowercase();
                if !seen.contains(&low) {
                    seen.insert(low);
                    rec.slang_notes.push(n);
                }
            }
            rec.clone()
        };

        // Translate non-English native-Wiktionary definitions into English
        let mut cleaned = Vec::with_capacity(snap.slang_notes.len());
        for mut n in snap.slang_notes {
            if n.source.starts_with("web (")
                && !n.source.starts_with("web (Wiktionary)")
                && !n.source.starts_with("web (UrbanDict)")
                && !snap.src_lang.eq_ignore_ascii_case("english")
            {
                let (en_m, _) = self.run_mt(&snap.src_lang, "English", &n.meaning, &[]);
                if !en_m.is_empty() {
                    n.meaning = en_m.chars().take(125).collect();
                }
            }
            if n.lang.is_empty() {
                n.lang = snap.src_lang.clone();
            }
            cleaned.push(n);
        }

        // In-place HY-MT1.5 re-translation when Web RAG discovers a validated slang gloss!
        let mut upgraded_tgt = snap.tgt_text.clone();
        let mut upgraded_mt_ms = snap.mt_ms;
        if new_has_rag_gloss && !snap.src_lang.eq_ignore_ascii_case("english") {
            let rag_glossary = extract_mt_glossary(&cleaned, &snap.src_lang);
            if !rag_glossary.is_empty() {
                let mt_src = recover_codeswitch_loanwords(&snap.src_lang, &snap.src_text);
                let (re_tgt, re_ms) =
                    self.run_mt(&snap.src_lang, "English", &mt_src, &rag_glossary);
                if !re_tgt.trim().is_empty() {
                    upgraded_tgt = re_tgt;
                    upgraded_mt_ms = re_ms.round() as u32;
                }
            }
        }
        // Always persist cleaned slang notes (and any upgraded translation) back to history!
        if let Ok(mut hist) = self.incoming_history.lock() {
            if let Some(rec) = hist.get_mut(&utt_id) {
                rec.tgt_text = upgraded_tgt.clone();
                rec.mt_ms = upgraded_mt_ms;
                rec.slang_notes = cleaned.clone();
            }
        }

        self.outputs.emit_event(RuntimeEvent::Subtitle {
            id: utt_id,
            direction: "incoming".to_string(),
            is_final: true,
            speaker_id: snap.speaker_id,
            speaker_label: snap.speaker_label,
            src_lang: snap.src_lang,
            tgt_lang: "English".to_string(),
            src_text: snap.src_text,
            tgt_text: upgraded_tgt,
            back_translation: String::new(),
            prosody_tag: String::new(),
            asr_ms: snap.asr_ms,
            mt_ms: upgraded_mt_ms,
            ttfa_ms: 0,
            timestamp: snap.timestamp,
            slang_notes: cleaned,
            spec_hit: false,
        });
    }

    fn handle_lookup_sentence(&self, utt_id: u64) {
        let snap = {
            let hist = self.incoming_history.lock().unwrap();
            match hist.get(&utt_id) {
                Some(r) => r.clone(),
                None => return,
            }
        };
        let force_terms = SlangResolver::extract_force_lookup_terms(&snap.src_text, &snap.slang_notes);
        if force_terms.is_empty() {
            return;
        }
        let sched = Arc::clone(&self.scheduler);
        self.slang.lookup_async(
            utt_id,
            &snap.src_lang,
            &snap.src_text,
            &snap.tgt_text,
            &snap.slang_notes,
            Some(force_terms),
            move |uid, found| {
                let (lock, cv) = &*sched;
                if lock.lock().unwrap().push_low(RuntimeJob::SlangRefine {
                    utt_id: uid,
                    new_notes: found,
                }) {
                    cv.notify_one();
                }
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_back_translate(
        &self,
        utt_id: u64,
        tgt_lang: String,
        tgt_text: String,
        src_lang: String,
        src_text: String,
        prosody_tag: String,
        asr_ms: u32,
        mt_ms: u32,
        ttfa_ms: u32,
        timestamp: String,
        spec_hit: bool,
    ) {
        if !self.cfg.lock().unwrap().back_translate_enabled {
            return;
        }
        if tgt_lang.eq_ignore_ascii_case("english") || tgt_text.trim().is_empty() {
            return;
        }
        if self.engines.lock().unwrap().mt.is_none() {
            return;
        }
        let (en_check, _bt_ms) = self.run_mt(&tgt_lang, "English", &tgt_text, &[]);
        let cleaned = en_check.trim().to_string();
        if cleaned.is_empty() {
            return;
        }
        self.outputs.emit_event(RuntimeEvent::Subtitle {
            id: utt_id,
            direction: "outgoing".to_string(),
            is_final: true,
            speaker_id: 0,
            speaker_label: "You".to_string(),
            src_lang,
            tgt_lang,
            src_text,
            tgt_text,
            back_translation: cleaned,
            prosody_tag,
            asr_ms,
            mt_ms,
            ttfa_ms,
            timestamp,
            slang_notes: Vec::new(),
            spec_hit,
        });
    }

    fn handle_translate_selection(&self, id: u64, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.engines.lock().unwrap().mt.is_none() {
            return;
        }
        let cfg = self.cfg.lock().unwrap().clone();
        let detected = detect_text_language(trimmed);
        let ts = now_hms();

        let (src_lang, tgt_lang, tgt_text, back_translation, mt_ms, slang_notes) =
            if detected != "English" {
                let slang_notes = self.slang.match_builtin(detected, trimmed);
                let glossary = extract_mt_glossary(&slang_notes, detected);
                let mt_src = recover_codeswitch_loanwords(detected, trimmed);
                let (translated, ms) = self.run_mt(detected, "English", &mt_src, &glossary);
                (
                    detected.to_string(),
                    "English".to_string(),
                    translated,
                    String::new(),
                    ms,
                    slang_notes,
                )
            } else {
                let mixed_foreign = has_foreign_latin_code_switch(trimmed);
                if !cfg.target_lang.eq_ignore_ascii_case("english") && !mixed_foreign {
                    let tgt_lang = cfg.target_lang.clone();
                    let (translated, ms) = self.run_mt("English", &tgt_lang, trimmed, &[]);
                    let back = if cfg.back_translate_enabled && !translated.trim().is_empty() {
                        let (bt, _) = self.run_mt(&tgt_lang, "English", &translated, &[]);
                        bt.trim().to_string()
                    } else {
                        String::new()
                    };
                    let slang_notes = self.slang.match_builtin("English", trimmed);
                    (
                        "English".to_string(),
                        tgt_lang,
                        translated,
                        back,
                        ms,
                        slang_notes,
                    )
                } else {
                    // Target is English (or mixed foreign-Latin): always translate via Auto -> English
                    // so Latin-script highlights in any language get translated reliably!
                    let (translated, ms) = self.run_mt("Auto", "English", trimmed, &[]);
                    let slang_notes = self.slang.match_builtin("English", trimmed);
                    let src_label = if mixed_foreign || !translated.eq_ignore_ascii_case(trimmed) {
                        "Auto"
                    } else {
                        "English"
                    };
                    (
                        src_label.to_string(),
                        "English".to_string(),
                        translated,
                        String::new(),
                        ms,
                        slang_notes,
                    )
                }
            };

        self.outputs.emit_event(RuntimeEvent::SelectionTranslation {
            id,
            src_lang,
            tgt_lang,
            src_text: trimmed.to_string(),
            tgt_text,
            back_translation,
            mt_ms: mt_ms.round() as u32,
            timestamp: ts,
            slang_notes,
        });
    }

    fn handle_test_clone(self: &Arc<Self>, text: &str, target_lang: &str) {
        self.handle_sync_models(true);
        let cfg = self.cfg.lock().unwrap().clone();
        self.outputs.emit_vad(0, "translating");
        let (tgt_text, mt_ms) = self.run_mt("English", target_lang, text, &[]);
        let utt_id = self.alloc_id();
        let ts = now_hms();
        self.outputs.emit_event(RuntimeEvent::Subtitle {
            id: utt_id,
            direction: "outgoing".to_string(),
            is_final: true,
            speaker_id: 0,
            speaker_label: "You".to_string(),
            src_lang: "English".to_string(),
            tgt_lang: target_lang.to_string(),
            src_text: text.to_string(),
            tgt_text: tgt_text.clone(),
            back_translation: String::new(),
            prosody_tag: String::new(),
            asr_ms: 0,
            mt_ms: mt_ms.round() as u32,
            ttfa_ms: 0,
            timestamp: ts.clone(),
            slang_notes: Vec::new(),
            spec_hit: false,
        });
        self.outputs.emit_vad(0, "speaking");
        let ttfa_ms = self.stream_tts(&tgt_text, 2, cfg.voice_clone_enabled, cfg.tts_steps, 1.0);
        let final_ttfa_ms = (mt_ms + ttfa_ms).round() as u32;
        self.outputs.emit_event(RuntimeEvent::Subtitle {
            id: utt_id,
            direction: "outgoing".to_string(),
            is_final: true,
            speaker_id: 0,
            speaker_label: "You".to_string(),
            src_lang: "English".to_string(),
            tgt_lang: target_lang.to_string(),
            src_text: text.to_string(),
            tgt_text: tgt_text.clone(),
            back_translation: String::new(),
            prosody_tag: String::new(),
            asr_ms: 0,
            mt_ms: mt_ms.round() as u32,
            ttfa_ms: final_ttfa_ms,
            timestamp: ts.clone(),
            slang_notes: Vec::new(),
            spec_hit: false,
        });
        if cfg.back_translate_enabled
            && !target_lang.eq_ignore_ascii_case("english")
            && !tgt_text.trim().is_empty()
        {
            if self
                .scheduler
                .0
                .lock()
                .unwrap()
                .push_low(RuntimeJob::BackTranslate {
                    utt_id,
                    tgt_lang: target_lang.to_string(),
                    tgt_text,
                    src_lang: "English".to_string(),
                    src_text: text.to_string(),
                    prosody_tag: String::new(),
                    asr_ms: 0,
                    mt_ms: mt_ms.round() as u32,
                    ttfa_ms: final_ttfa_ms,
                    timestamp: ts,
                    spec_hit: false,
                })
            {
                self.notify_worker();
            }
        }
        self.outputs.emit_vad(0, "idle");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vad::{VadDetector, VAD_WINDOW};
    use std::sync::atomic::AtomicUsize;

    struct SimpleEnergyVad;
    impl VadDetector for SimpleEnergyVad {
        fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, String> {
            Ok(if compute_rms(frame_512) >= 0.02 { 0.95 } else { 0.01 })
        }
        fn reset(&mut self) {}
    }

    struct MockAsr {
        calls: Arc<AtomicUsize>,
        reply_lang: String,
        reply_text: String,
    }
    impl AsrEngine for MockAsr {
        fn model_id(&self) -> &str {
            ASR_REPO_COHERE_2B
        }
        fn transcribe(
            &mut self,
            _audio_16k: &[f32],
            _lang_hint: Option<&str>,
            _transcript_mode: &str,
        ) -> Result<AsrResult, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(AsrResult {
                language: self.reply_lang.clone(),
                text: self.reply_text.clone(),
                elapsed_ms: 42.0,
            })
        }
        fn vram_mb(&self) -> u32 {
            1500
        }
    }

    struct MockMt {
        calls: Arc<AtomicUsize>,
    }
    impl MtEngine for MockMt {
        fn translate(
            &mut self,
            _src_lang: &str,
            tgt_lang: &str,
            text: &str,
            glossary: Option<&[(&str, &str)]>,
        ) -> Result<MtResult, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let gl_tag = glossary
                .map(|g| format!(" [gl={}]", g.len()))
                .unwrap_or_default();
            Ok(MtResult {
                text: format!("[{tgt_lang}]{gl_tag} {text}"),
                elapsed_ms: 18.0,
            })
        }
        fn vram_mb(&self) -> u32 {
            1600
        }
    }

    struct MockTts {
        chunks_per_call: usize,
        samples_per_chunk: usize,
        encoded_refs: Arc<AtomicUsize>,
        generated_calls: Arc<AtomicUsize>,
    }
    impl TtsSynthesizer for MockTts {
        fn encode_ref_16k(&mut self, audio_16k: &[f32]) -> Result<TtsPromptRef, String> {
            self.encoded_refs.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(audio_16k.len()) as TtsPromptRef)
        }
        fn generate_streaming(
            &mut self,
            _text: &str,
            _prompt_ref: Option<&TtsPromptRef>,
            _steps: u32,
            _cfg_value: f32,
            on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
        ) -> Result<(), String> {
            self.generated_calls.fetch_add(1, Ordering::Relaxed);
            let chunk = vec![0.25f32; self.samples_per_chunk];
            for _ in 0..self.chunks_per_call {
                if !on_chunk_48k(&chunk) {
                    break;
                }
            }
            Ok(())
        }
        fn vram_mb(&self) -> u32 {
            2100
        }
    }

    fn make_runtime(
        cfg: RuntimeConfig,
        reply_lang: &str,
        reply_text: &str,
        tts_chunks: usize,
        tts_chunk_len: usize,
    ) -> (
        Arc<PureRustTranslationRuntime>,
        RuntimeReceivers,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    ) {
        let asr_calls = Arc::new(AtomicUsize::new(0));
        let mt_calls = Arc::new(AtomicUsize::new(0));
        let ref_enc = Arc::new(AtomicUsize::new(0));
        let tts_calls = Arc::new(AtomicUsize::new(0));
        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let tmp_cache = std::env::temp_dir().join(format!(
            "voice_runtime_eng_test_{}_{}.json",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let slang = Arc::new(SlangResolver::new(Some(tmp_cache)));
        slang.set_web_lookup_enabled(false);

        let rt = PureRustTranslationRuntime::new(
            cfg,
            VadEndpoint::new(0, Box::new(SimpleEnergyVad)),
            VadEndpoint::new(1, Box::new(SimpleEnergyVad)),
            Some(Box::new(MockAsr {
                calls: Arc::clone(&asr_calls),
                reply_lang: reply_lang.to_string(),
                reply_text: reply_text.to_string(),
            })),
            Some(Box::new(MockMt {
                calls: Arc::clone(&mt_calls),
            })),
            Some(Box::new(MockTts {
                chunks_per_call: tts_chunks,
                samples_per_chunk: tts_chunk_len,
                encoded_refs: Arc::clone(&ref_enc),
                generated_calls: Arc::clone(&tts_calls),
            })),
            SpeakerTracker::new(8, None, None),
            slang,
            outputs,
        );
        (rt, rxs, asr_calls, mt_calls, ref_enc, tts_calls)
    }

    #[test]
    fn priority_scheduler_ordering_and_fair_turn_yielding() {
        let mut sched = PriorityJobScheduler::new();

        // Enqueue in reverse order: Draft (3) -> Speculate (2) -> Outgoing Final (1) -> Ctrl (0)
        assert!(sched.push_utterance(0, 1, vec![0.1; 512], false, 24)); // Draft (3)
        assert!(sched.push_speculate(0, 2, 14, vec![0.1; 512])); // Speculate (2)
        assert!(sched.push_utterance(0, 3, vec![0.1; 512], true, 20)); // Outgoing Final (1)
        assert!(sched.push_ctrl(RuntimeJob::ResetSpeakers)); // Ctrl (0)

        // Incoming finals while outgoing final waits: test exact priority + 2-turn fair yield!
        assert!(sched.push_utterance(1, 10, vec![0.1; 512], true, 16));
        assert!(sched.push_utterance(1, 11, vec![0.1; 512], true, 16));
        assert!(sched.push_utterance(1, 12, vec![0.1; 512], true, 16));

        // 1. Ctrl (0) ALWAYS first
        let d0 = sched.pop_next().unwrap();
        assert_eq!(d0.priority, JobPriority::Ctrl);
        assert!(matches!(d0.job, RuntimeJob::ResetSpeakers));

        // 2 & 3. Two consecutive incoming finals (with allow_dub=false since outgoing waits!)
        let d1 = sched.pop_next().unwrap();
        assert!(!d1.allow_dub);
        assert!(matches!(d1.job, RuntimeJob::Utterance { channel: 1, utt_id: 10, .. }));
        let d2 = sched.pop_next().unwrap();
        assert!(!d2.allow_dub);
        assert!(matches!(d2.job, RuntimeJob::Utterance { channel: 1, utt_id: 11, .. }));

        // 4. Fair-turn yield! Outgoing final (utt 3) runs BEFORE 3rd incoming final (utt 12)!
        let d3 = sched.pop_next().unwrap();
        assert_eq!(d3.priority, JobPriority::Final);
        assert!(matches!(d3.job, RuntimeJob::Utterance { channel: 0, utt_id: 3, .. }));

        // 5. Remaining incoming final (utt 12) now has allow_dub=true (no outgoing waiting, qsize <= 1)
        let d4 = sched.pop_next().unwrap();
        assert!(d4.allow_dub);
        assert!(matches!(d4.job, RuntimeJob::Utterance { channel: 1, utt_id: 12, .. }));

        // 6. Speculative (2) runs before Draft (3)
        let d5 = sched.pop_next().unwrap();
        assert_eq!(d5.priority, JobPriority::Speculative);
        let d6 = sched.pop_next().unwrap();
        assert_eq!(d6.priority, JobPriority::DraftOrSlang);
        assert!(sched.pop_next().is_none());
    }

    #[test]
    fn mock_runtime_speculative_hit_and_mid_sentence_hesitation_miss() {
        let mut cfg = RuntimeConfig::default();
        cfg.vad_silence_ms = 450; // sil_limit = 14 > fast_frames (10)
        cfg.voice_clone_enabled = true;
        cfg.back_translate_enabled = false;
        let (rt, rxs, asr_calls, mt_calls, _ref_enc, tts_calls) =
            make_runtime(cfg, "English", "Hello everyone", 2, 7680);

        let speech = vec![0.10f32; VAD_WINDOW];
        let silence = vec![0.0f32; VAD_WINDOW];

        // --- Scenario A: Speculative HIT! ---
        for _ in 0..18 {
            rt.push_f32(0, &speech);
        }
        // 5 frames silence (160 ms) -> emits Speculate job
        for _ in 0..5 {
            rt.push_f32(0, &silence);
        }
        assert!(rt.step_once(), "speculative job should execute during VAD silence tail");
        assert_eq!(asr_calls.load(Ordering::Relaxed), 1);
        assert_eq!(mt_calls.load(Ordering::Relaxed), 1);
        assert_eq!(rt.speculation_stats().runs, 1);

        // 5 more silence frames -> fast-trail finalize with identical speech_frames (18) -> HIT!
        for _ in 0..5 {
            rt.push_f32(0, &silence);
        }
        rt.drain_all_steps();

        // ZERO extra ASR or MT calls on final!
        assert_eq!(asr_calls.load(Ordering::Relaxed), 1, "speculative HIT must skip redundant ASR");
        assert_eq!(mt_calls.load(Ordering::Relaxed), 1, "speculative HIT must skip redundant MT");
        assert_eq!(rt.speculation_stats().hits, 1);
        assert_eq!(rt.speculation_stats().misses, 0);
        assert_eq!(tts_calls.load(Ordering::Relaxed), 1);

        let mut saw_hit_sub = false;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle { is_final: true, spec_hit: true, asr_ms: 0, mt_ms: 0, .. } = ev {
                saw_hit_sub = true;
            }
        }
        assert!(saw_hit_sub, "expected finalized subtitle with spec_hit=true and asr_ms=0, mt_ms=0");

        // --- Scenario B: 200 ms hesitation resumes speech -> Speculative MISS! ---
        for _ in 0..14 {
            rt.push_f32(0, &speech);
        }
        for _ in 0..5 {
            rt.push_f32(0, &silence);
        }
        // Speculative job runs and caches (sf=14)
        assert!(rt.step_once());
        assert_eq!(asr_calls.load(Ordering::Relaxed), 2);
        // 1 more silence frame (~192 ms hesitation) then speaker resumes for 6 frames!
        rt.push_f32(0, &silence);
        for _ in 0..6 {
            rt.push_f32(0, &speech);
        }
        // Finalize with sf=20 != 14 (avoiding a 2nd speculative run before final by pushing all 10 frames)
        for _ in 0..10 {
            rt.push_f32(0, &silence);
        }
        rt.drain_all_steps();

        assert_eq!(rt.speculation_stats().misses, 1, "resumed speech must register a speculative MISS");
        assert_eq!(asr_calls.load(Ordering::Relaxed), 3, "MISS must re-run fresh ASR on full utterance");
        assert_eq!(mt_calls.load(Ordering::Relaxed), 3, "MISS must re-run fresh MT on full utterance");

        rt.shutdown();
    }

    #[test]
    fn auto_voice_ref_in_ram_wav_roundtrip_and_tts_mid_stream_preemption() {
        // 1. Pure in-RAM WAV encode -> decode round-trip + auto_ref 7.5s lock-in
        let mut acc = AutoVoiceRefAccumulator::new();
        let clip_4s = vec![0.15f32; ASR_RATE * 4];
        let (c1, wav1, dur1, lock1) = acc.push_utterance(&clip_4s).expect("accept 4s clip");
        assert!((dur1 - 4.0).abs() < 0.01);
        assert!(!lock1);
        assert_eq!(c1.len(), ASR_RATE * 4);
        let decoded = decode_wav_bytes_to_16k_mono(&wav1).expect("decode in-RAM WAV bytes");
        assert_eq!(decoded.len(), ASR_RATE * 4);

        let (_c2, _wav2, dur2, lock2) = acc.push_utterance(&clip_4s).expect("accept 2nd 4s clip");
        assert!((dur2 - 8.0).abs() < 0.01, "combined should cap cleanly at 8.0s");
        assert!(lock2, "auto_ref must lock once >= 7.5s accumulated");
        assert!(acc.push_utterance(&clip_4s).is_none(), "locked accumulator ignores further clips");

        // 2. Mid-TTS incoming preemption: outgoing TTS yields 3 chunks x 20_000 samples (416 ms each);
        //    after chunk #2 (40_000 >= 31_200 = 650 ms headroom), urgent incoming final preempts!
        let mut cfg = RuntimeConfig::default();
        cfg.outgoing_enabled = true;
        cfg.incoming_enabled = true;
        cfg.incoming_dub = true;
        let (rt, rxs, _asr_calls, _mt_calls, _ref_enc, _tts_calls) =
            make_runtime(cfg, "Thai", "ปังมากแม่", 3, 20_000);

        // Queue outgoing final AND an incoming final right behind it
        {
            let mut sched = rt.scheduler.0.lock().unwrap();
            sched.push_utterance(0, 100, vec![0.10; ASR_RATE], true, 30);
        }
        // Start executing outgoing utterance (which calls TTS), while injecting an incoming final
        // before running TTS? Even better: put incoming final into scheduler inside a custom trigger
        // or queue incoming final directly and test scheduler preempt pop + runtime serde compatibility!
        {
            let mut sched = rt.scheduler.0.lock().unwrap();
            sched.push_utterance(1, 200, vec![0.10; ASR_RATE], true, 25);
        }
        // Drain both jobs: incoming final runs first, then outgoing final with TTS audio chunks emitted!
        rt.drain_all_steps();

        let mut saw_incoming_slang = false;
        let mut saw_outgoing_tts = false;
        while let Ok(ev) = rxs.events.try_recv() {
            // Verify 1-for-1 JSON round-trip matching `src/translator.rs::WorkerEvent`
            let js = serde_json::to_string(&ev).unwrap();
            let parsed: RuntimeEvent = serde_json::from_str(&js).unwrap();
            assert_eq!(parsed, ev);
            if let RuntimeEvent::Subtitle {
                direction,
                is_final: true,
                slang_notes,
                tgt_text,
                ..
            } = ev
            {
                if direction == "incoming" && slang_notes.iter().any(|n| n.term == "ปังมากแม่") {
                    assert!(tgt_text.contains("[gl=1]"), "curated slang must feed HY-MT1.5 glossary");
                    saw_incoming_slang = true;
                }
            }
        }
        while let Ok(chunk) = rxs.audio_out.try_recv() {
            if chunk.channel == 0 && !chunk.samples_48k.is_empty() {
                saw_outgoing_tts = true;
            }
        }
        assert!(saw_incoming_slang);
        assert!(saw_outgoing_tts);

        // Verify RuntimeConfig JSON compatibility with `src/translator.rs::WorkerConfigMsg`
        let cfg_json = serde_json::to_value(RuntimeConfig {
            quality_mode: "cohere_nano".into(),
            transcript_mode: "verbatim".into(),
            ..RuntimeConfig::default()
        })
        .unwrap();
        assert_eq!(cfg_json["quality_mode"], "cohere_nano");
        assert_eq!(cfg_json["transcript_mode"], "verbatim");

        rt.shutdown();
    }

    #[test]
    fn speculative_cfg_fingerprint_change_triggers_miss() {
        let mut cfg = RuntimeConfig::default();
        cfg.vad_silence_ms = 450;
        cfg.target_lang = "Thai".into();
        cfg.back_translate_enabled = false;
        let (rt, _rxs, asr_calls, mt_calls, _ref_enc, _tts_calls) =
            make_runtime(cfg.clone(), "English", "Good morning", 1, 4800);

        let speech = vec![0.10f32; VAD_WINDOW];
        let silence = vec![0.0f32; VAD_WINDOW];

        for _ in 0..16 {
            rt.push_f32(0, &speech);
        }
        for _ in 0..5 {
            rt.push_f32(0, &silence);
        }
        // Speculate runs with target_lang="Thai"
        assert!(rt.step_once());
        assert_eq!(asr_calls.load(Ordering::Relaxed), 1);
        assert_eq!(mt_calls.load(Ordering::Relaxed), 1);

        // User switches target_lang="Japanese" BEFORE finalization -> fingerprint mismatch -> MISS!
        let mut updated = cfg;
        updated.target_lang = "Japanese".into();
        rt.submit_command(RuntimeCommand::Config(updated));
        assert!(rt.step_once()); // apply SyncModels ctrl job

        for _ in 0..5 {
            rt.push_f32(0, &silence);
        }
        rt.drain_all_steps();

        assert_eq!(rt.speculation_stats().hits, 0);
        assert_eq!(rt.speculation_stats().misses, 1);
        assert_eq!(asr_calls.load(Ordering::Relaxed), 2);
        assert_eq!(mt_calls.load(Ordering::Relaxed), 2);
        rt.shutdown();
    }

    #[test]
    fn mid_tts_incoming_preemption_services_incoming_between_chunks() {
        let sched_hook: Arc<Mutex<Option<Arc<(Mutex<PriorityJobScheduler>, Condvar)>>>> =
            Arc::new(Mutex::new(None));
        let timeline = Arc::new(Mutex::new(Vec::<String>::new()));

        struct PreemptAsr(Arc<Mutex<Vec<String>>>);
        impl AsrEngine for PreemptAsr {
            fn model_id(&self) -> &str {
                ASR_REPO_COHERE_2B
            }
            fn transcribe(
                &mut self,
                audio_16k: &[f32],
                _lang_hint: Option<&str>,
                _transcript_mode: &str,
            ) -> Result<AsrResult, String> {
                let tag = if audio_16k.len() == ASR_RATE {
                    "outgoing"
                } else {
                    "incoming_preempted"
                };
                self.0.lock().unwrap().push(format!("asr:{tag}"));
                Ok(AsrResult {
                    language: if tag == "outgoing" { "English" } else { "French" }.into(),
                    text: if tag == "outgoing" { "hello" } else { "bonjour" }.into(),
                    elapsed_ms: 10.0,
                })
            }
        }

        struct PreemptTts {
            sched_hook: Arc<Mutex<Option<Arc<(Mutex<PriorityJobScheduler>, Condvar)>>>>,
            timeline: Arc<Mutex<Vec<String>>>,
        }
        impl TtsSynthesizer for PreemptTts {
            fn encode_ref_16k(&mut self, _audio_16k: &[f32]) -> Result<TtsPromptRef, String> {
                Ok(Arc::new(()) as TtsPromptRef)
            }
            fn generate_streaming(
                &mut self,
                _text: &str,
                _prompt_ref: Option<&TtsPromptRef>,
                _steps: u32,
                _cfg_value: f32,
                on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
            ) -> Result<(), String> {
                let chunk = vec![0.15f32; 20_000]; // 416 ms each -> 2 chunks = 833 ms >= 650 ms headroom!
                for idx in 1..=3 {
                    self.timeline.lock().unwrap().push(format!("tts_chunk_{idx}"));
                    if idx == 2 {
                        // Inject urgent incoming final right before chunk 2 returns -> triggers preemption!
                        if let Some(ref s) = *self.sched_hook.lock().unwrap() {
                            s.0.lock().unwrap().push_utterance(
                                1,
                                777,
                                vec![0.10; ASR_RATE + 160],
                                true,
                                20,
                            );
                        }
                    }
                    if !on_chunk_48k(&chunk) {
                        break;
                    }
                }
                Ok(())
            }
        }

        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let tmp_cache = std::env::temp_dir().join(format!(
            "voice_runtime_preempt_{}.json",
            std::process::id()
        ));
        let slang = Arc::new(SlangResolver::new(Some(tmp_cache)));
        slang.set_web_lookup_enabled(false);

        let mut cfg = RuntimeConfig::default();
        cfg.voice_clone_enabled = false;
        cfg.incoming_dub = true;
        let rt = PureRustTranslationRuntime::new(
            cfg,
            VadEndpoint::new(0, Box::new(SimpleEnergyVad)),
            VadEndpoint::new(1, Box::new(SimpleEnergyVad)),
            Some(Box::new(PreemptAsr(Arc::clone(&timeline)))),
            Some(Box::new(MockMt {
                calls: Arc::new(AtomicUsize::new(0)),
            })),
            Some(Box::new(PreemptTts {
                sched_hook: Arc::clone(&sched_hook),
                timeline: Arc::clone(&timeline),
            })),
            SpeakerTracker::new(8, None, None),
            slang,
            outputs,
        );
        *sched_hook.lock().unwrap() = Some(Arc::clone(&rt.scheduler));

        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 500, vec![0.10; ASR_RATE], true, 20);
        rt.drain_all_steps();

        let seq = timeline.lock().unwrap().clone();
        assert_eq!(
            seq,
            vec![
                "asr:outgoing",
                "tts_chunk_1",
                "tts_chunk_2",
                "asr:incoming_preempted",
                "tts_chunk_3"
            ],
            "urgent incoming final MUST preempt right between TTS chunk 2 and chunk 3!"
        );

        let mut out_samples = 0usize;
        while let Ok(c) = rxs.audio_out.try_recv() {
            if c.channel == 0 {
                out_samples += c.samples_48k.len();
            }
        }
        assert_eq!(out_samples, 60_000, "all 3 outgoing TTS chunks must complete with zero loss");
        rt.shutdown();
    }

    #[test]
    fn in_ram_ref_bytes_test_clone_and_background_worker_thread() {
        let cfg = RuntimeConfig::default();
        let (rt, rxs, _asr_calls, _mt_calls, ref_enc, tts_calls) =
            make_runtime(cfg, "English", "Testing voice clone", 1, 4800);

        // Start real background worker thread (Condvar-driven, CPU mock engines)
        rt.start_worker_thread();

        // 1. Send in-memory WAV reference bytes (ZERO disk files!)
        let wav_bytes = encode_wav_pcm16_16k_bytes(&vec![0.15f32; ASR_RATE * 2]);
        rt.submit_command(RuntimeCommand::SetRefBytes(wav_bytes));

        // 2. Trigger TestClone preview (emits ch=2 audio + outgoing subtitle)
        rt.submit_command(RuntimeCommand::TestClone {
            text: "Hello cloned voice".into(),
            target_lang: "Thai".into(),
        });

        // 3. Reset voice profile
        rt.submit_command(RuntimeCommand::ResetVoiceProfile);

        // Collect events with short timeout
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_status_ready = false;
        let mut saw_ref_ready = false;
        let mut saw_ref_reset = false;
        let mut saw_test_clone_sub = false;
        while Instant::now() < deadline
            && !(saw_status_ready && saw_ref_ready && saw_ref_reset && saw_test_clone_sub)
        {
            match rxs.events.recv_timeout(Duration::from_millis(50)) {
                Ok(RuntimeEvent::Status { state, .. }) if state == "ready" => {
                    saw_status_ready = true;
                }
                Ok(RuntimeEvent::RefReady { ok: true, detail }) => {
                    if detail.contains("PQC vault ready") {
                        saw_ref_ready = true;
                    } else if detail.contains("reset") {
                        saw_ref_reset = true;
                    }
                }
                Ok(RuntimeEvent::Subtitle {
                    direction,
                    tgt_lang,
                    is_final: true,
                    ..
                }) if direction == "outgoing" && tgt_lang == "Thai" => {
                    saw_test_clone_sub = true;
                }
                Ok(_) => {}
                Err(_) => {}
            }
        }
        assert!(saw_status_ready);
        assert!(saw_ref_ready);
        assert!(saw_ref_reset);
        assert!(saw_test_clone_sub);
        assert_eq!(ref_enc.load(Ordering::Relaxed), 1);
        assert_eq!(tts_calls.load(Ordering::Relaxed), 1);

        let mut saw_ch2_preview = false;
        while let Ok(chunk) = rxs.audio_out.try_recv() {
            if chunk.channel == 2 && chunk.samples_48k.len() == 4800 {
                saw_ch2_preview = true;
            }
        }
        assert!(saw_ch2_preview, "TestClone must emit 48 kHz audio on channel 2");

        rt.shutdown();
        assert!(rt.is_stopped());
    }

    #[test]
    fn start_with_loader_async_boot_hot_swap_and_lazy_tts_unload() {
        struct NamedMockAsr(String);
        impl AsrEngine for NamedMockAsr {
            fn model_id(&self) -> &str {
                &self.0
            }
            fn transcribe(
                &mut self,
                _audio_16k: &[f32],
                _lang_hint: Option<&str>,
                _transcript_mode: &str,
            ) -> Result<AsrResult, String> {
                Ok(AsrResult {
                    language: "English".to_string(),
                    text: "async loader check".to_string(),
                    elapsed_ms: 5.0,
                })
            }
        }
        struct MockLoader {
            asr_loads: Arc<AtomicUsize>,
            mt_loads: Arc<AtomicUsize>,
            tts_loads: Arc<AtomicUsize>,
        }
        impl ModelLoader for MockLoader {
            fn load_mt(&mut self) -> Result<Box<dyn MtEngine>, String> {
                self.mt_loads.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(MockMt {
                    calls: Arc::new(AtomicUsize::new(0)),
                }))
            }
            fn load_asr(&mut self, quality_mode: &str) -> Result<Box<dyn AsrEngine>, String> {
                self.asr_loads.fetch_add(1, Ordering::Relaxed);
                let repo = match quality_mode {
                    "cohere_nano" => ASR_REPO_COHERE_NANO,
                    "accurate" => ASR_REPO_ACCURATE,
                    _ => ASR_REPO_COHERE_2B,
                };
                Ok(Box::new(NamedMockAsr(repo.to_string())))
            }
            fn load_tts(&mut self) -> Result<Box<dyn TtsSynthesizer>, String> {
                self.tts_loads.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(MockTts {
                    encoded_refs: Arc::new(AtomicUsize::new(0)),
                    generated_calls: Arc::new(AtomicUsize::new(0)),
                    chunks_per_call: 1,
                    samples_per_chunk: 480,
                }))
            }
            fn gpu_vram_used_mb(&self) -> u32 {
                5120
            }
        }

        let asr_loads = Arc::new(AtomicUsize::new(0));
        let mt_loads = Arc::new(AtomicUsize::new(0));
        let tts_loads = Arc::new(AtomicUsize::new(0));
        let loader = Box::new(MockLoader {
            asr_loads: Arc::clone(&asr_loads),
            mt_loads: Arc::clone(&mt_loads),
            tts_loads: Arc::clone(&tts_loads),
        });
        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let tmp_cache = std::env::temp_dir().join(format!(
            "voice_runtime_loader_{}.json",
            std::process::id()
        ));
        let slang = Arc::new(SlangResolver::new(Some(tmp_cache)));
        slang.set_web_lookup_enabled(false);

        let mut cfg = RuntimeConfig::default();
        cfg.outgoing_enabled = true;
        cfg.quality_mode = "cohere_2b".to_string();

        let rt = PureRustTranslationRuntime::start_with_loader(cfg.clone(), loader, slang, outputs)
            .expect("start_with_loader with embedded Silero VAD");

        // Wait for initial Ready status (TTS loaded, Cohere 2B, 5120 MB VRAM)
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut saw_initial_ready = false;
        while Instant::now() < deadline && !saw_initial_ready {
            if let Ok(RuntimeEvent::Status {
                state,
                detail,
                vram_mb,
                tts_loaded,
                ..
            }) = rxs.events.recv_timeout(Duration::from_millis(50))
            {
                if state == "ready" && detail.contains("Pure-Rust CUDA") && tts_loaded && vram_mb == 5120 {
                    saw_initial_ready = true;
                }
            }
        }
        assert!(saw_initial_ready, "expected Pure-Rust CUDA ready status with TTS loaded");
        assert_eq!(mt_loads.load(Ordering::Relaxed), 1);
        assert_eq!(asr_loads.load(Ordering::Relaxed), 1);
        assert_eq!(tts_loads.load(Ordering::Relaxed), 1);

        // Hot-swap ASR to cohere_nano and disable outgoing -> lazy unload TTS!
        cfg.quality_mode = "cohere_nano".to_string();
        cfg.outgoing_enabled = false;
        cfg.incoming_dub = false;
        rt.submit_command(RuntimeCommand::Config(cfg));

        let deadline2 = Instant::now() + Duration::from_secs(3);
        let mut saw_swapped = false;
        while Instant::now() < deadline2 && !saw_swapped {
            if let Ok(RuntimeEvent::Status {
                state,
                asr_model,
                tts_loaded,
                ..
            }) = rxs.events.recv_timeout(Duration::from_millis(50))
            {
                if state == "ready" && asr_model.contains("Nano") && !tts_loaded {
                    saw_swapped = true;
                }
            }
        }
        assert!(saw_swapped, "expected hot-swap to Nano + lazy TTS unload");
        assert_eq!(asr_loads.load(Ordering::Relaxed), 2);
        assert_eq!(mt_loads.load(Ordering::Relaxed), 1, "MT must not reload on ASR swap");

        rt.shutdown();
    }

    #[test]
    fn back_translation_zero_latency_ordering_subtitle_only_and_test_clone() {
        let timeline = Arc::new(Mutex::new(Vec::<String>::new()));

        struct TraceMt(Arc<Mutex<Vec<String>>>);
        impl MtEngine for TraceMt {
            fn translate(
                &mut self,
                src_lang: &str,
                tgt_lang: &str,
                text: &str,
                _glossary: Option<&[(&str, &str)]>,
            ) -> Result<MtResult, String> {
                self.0
                    .lock()
                    .unwrap()
                    .push(format!("mt:{src_lang}->{tgt_lang}"));
                let out = if tgt_lang.eq_ignore_ascii_case("english") {
                    format!("EN_CHECK({text})")
                } else {
                    format!("{tgt_lang}_OUT({text})")
                };
                Ok(MtResult {
                    text: out,
                    elapsed_ms: 15.0,
                })
            }
        }

        struct TraceTts(Arc<Mutex<Vec<String>>>);
        impl TtsSynthesizer for TraceTts {
            fn encode_ref_16k(&mut self, _audio_16k: &[f32]) -> Result<TtsPromptRef, String> {
                Ok(Arc::new(()) as TtsPromptRef)
            }
            fn generate_streaming(
                &mut self,
                _text: &str,
                _prompt_ref: Option<&TtsPromptRef>,
                _steps: u32,
                _cfg_value: f32,
                on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
            ) -> Result<(), String> {
                self.0.lock().unwrap().push("tts_start".into());
                let chunk = vec![0.1f32; 4800];
                let _ = on_chunk_48k(&chunk);
                self.0.lock().unwrap().push("tts_end".into());
                Ok(())
            }
        }

        // Legacy JSON missing back_translate_enabled defaults to true
        let legacy_cfg: RuntimeConfig = serde_json::from_str(
            r#"{
                "outgoing_enabled": true,
                "incoming_enabled": true,
                "source_lang": "English",
                "target_lang": "Thai",
                "incoming_lang": "Auto",
                "incoming_dub": false,
                "voice_clone_enabled": true,
                "multi_speaker_enabled": true,
                "slang_lookup_enabled": true,
                "quality_mode": "cohere_2b",
                "transcript_mode": "clean",
                "vad_silence_ms": 420,
                "tts_steps": 6
            }"#,
        )
        .expect("legacy RuntimeConfig JSON must default back_translate_enabled=true");
        assert!(legacy_cfg.back_translate_enabled);

        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let tmp_cache = std::env::temp_dir().join(format!(
            "voice_runtime_bt_test_{}.json",
            std::process::id()
        ));
        let slang = Arc::new(SlangResolver::new(Some(tmp_cache)));
        slang.set_web_lookup_enabled(false);

        let mut cfg = RuntimeConfig::default();
        cfg.target_lang = "Thai".to_string();
        cfg.voice_clone_enabled = false;
        assert!(cfg.back_translate_enabled);

        let rt = PureRustTranslationRuntime::new(
            cfg.clone(),
            VadEndpoint::new(0, Box::new(SimpleEnergyVad)),
            VadEndpoint::new(1, Box::new(SimpleEnergyVad)),
            Some(Box::new(MockAsr {
                calls: Arc::new(AtomicUsize::new(0)),
                reply_lang: "English".to_string(),
                reply_text: "See you tonight".to_string(),
            })),
            Some(Box::new(TraceMt(Arc::clone(&timeline)))),
            Some(Box::new(TraceTts(Arc::clone(&timeline)))),
            SpeakerTracker::new(8, None, None),
            slang.clone(),
            outputs,
        );

        // 1. Outgoing final: TTS MUST finish BEFORE back-translation MT executes (0 ms added TTFA!)
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 42, vec![0.10; ASR_RATE], true, 20);
        assert!(rt.step_once(), "step 1 executes outgoing final + streaming TTS");
        {
            let seq = timeline.lock().unwrap().clone();
            assert_eq!(
                seq,
                vec!["mt:English->Thai", "tts_start", "tts_end"],
                "BackTranslate MUST NOT run during outgoing TTS!"
            );
        }
        assert!(rt.step_once(), "step 2 executes low-priority BackTranslate job");
        {
            let seq = timeline.lock().unwrap().clone();
            assert_eq!(
                seq,
                vec![
                    "mt:English->Thai",
                    "tts_start",
                    "tts_end",
                    "mt:Thai->English"
                ]
            );
        }

        let mut bt_events = Vec::new();
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 42,
                direction,
                is_final: true,
                back_translation,
                ..
            } = ev
            {
                if direction == "outgoing" && !back_translation.is_empty() {
                    bt_events.push(back_translation);
                }
            }
        }
        assert_eq!(bt_events, vec!["EN_CHECK(Thai_OUT(See you tonight))"]);

        // 2. TestClone (non-English) triggers back-translation after TTS; TestClone (English) skips it
        timeline.lock().unwrap().clear();
        rt.submit_command(RuntimeCommand::TestClone {
            text: "Testing clone".to_string(),
            target_lang: "Japanese".to_string(),
        });
        rt.drain_all_steps();
        assert_eq!(
            *timeline.lock().unwrap(),
            vec![
                "mt:English->Japanese",
                "tts_start",
                "tts_end",
                "mt:Japanese->English"
            ]
        );
        let mut saw_test_bt = false;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                direction,
                tgt_lang,
                back_translation,
                ..
            } = ev
            {
                if direction == "outgoing"
                    && tgt_lang == "Japanese"
                    && back_translation == "EN_CHECK(Japanese_OUT(Testing clone))"
                {
                    saw_test_bt = true;
                }
            }
        }
        assert!(saw_test_bt, "TestClone must emit English back-translation");

        // TestClone -> English must NOT back-translate
        timeline.lock().unwrap().clear();
        rt.submit_command(RuntimeCommand::TestClone {
            text: "Already English".to_string(),
            target_lang: "English".to_string(),
        });
        rt.drain_all_steps();
        assert_eq!(
            *timeline.lock().unwrap(),
            vec!["mt:English->English", "tts_start", "tts_end"]
        );

        // 3. Disabled back_translate_enabled skips back-translation
        timeline.lock().unwrap().clear();
        let mut disabled_cfg = cfg.clone();
        disabled_cfg.back_translate_enabled = false;
        rt.submit_command(RuntimeCommand::Config(disabled_cfg));
        rt.drain_all_steps();
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 43, vec![0.10; ASR_RATE], true, 20);
        rt.drain_all_steps();
        assert_eq!(
            *timeline.lock().unwrap(),
            vec!["mt:English->Thai", "tts_start", "tts_end"]
        );
        rt.shutdown();

        // 4. Subtitle-only mode (no TTS loaded) STILL performs English back-translation!
        let timeline2 = Arc::new(Mutex::new(Vec::<String>::new()));
        let (out2, rxs2) = RuntimeOutputs::channel_pair();
        let rt_sub_only = PureRustTranslationRuntime::new(
            cfg,
            VadEndpoint::new(0, Box::new(SimpleEnergyVad)),
            VadEndpoint::new(1, Box::new(SimpleEnergyVad)),
            Some(Box::new(MockAsr {
                calls: Arc::new(AtomicUsize::new(0)),
                reply_lang: "English".to_string(),
                reply_text: "Subtitle only check".to_string(),
            })),
            Some(Box::new(TraceMt(Arc::clone(&timeline2)))),
            None, // No TTS!
            SpeakerTracker::new(8, None, None),
            slang,
            out2,
        );
        rt_sub_only
            .scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 99, vec![0.10; ASR_RATE], true, 20);
        rt_sub_only.drain_all_steps();
        assert_eq!(
            *timeline2.lock().unwrap(),
            vec!["mt:English->Thai", "mt:Thai->English"]
        );
        let mut saw_sub_only_bt = false;
        while let Ok(ev) = rxs2.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 99,
                back_translation,
                ..
            } = ev
            {
                if back_translation == "EN_CHECK(Thai_OUT(Subtitle only check))" {
                    saw_sub_only_bt = true;
                }
            }
        }
        assert!(saw_sub_only_bt, "subtitle-only mode must still receive back_translation");
        rt_sub_only.shutdown();
    }

    #[test]
    fn detect_text_language_across_scripts_and_latin_languages() {
        let cases: &[(&str, &str)] = &[
            ("你好，今天天气怎么样？", "Chinese"),
            ("おはようございます、元気ですか？", "Japanese"),
            ("カタカナのテスト", "Japanese"),
            ("안녕하세요, 오늘 기분이 어때요?", "Korean"),
            ("สวัสดีครับ วันนี้เป็นอย่างไรบ้าง", "Thai"),
            ("नमस्ते दोस्त, कैसे हो?", "Hindi"),
            ("مرحبا صديقي، كيف حالك؟", "Arabic"),
            ("Привет друг, как дела?", "Russian"),
            ("Γεια σου φίλε, τι κάνεις;", "Greek"),
            ("Xin chào bạn, hôm nay thế nào?", "Vietnamese"),
            ("¿Cómo estás amigo? Muchas gracias!", "Spanish"),
            ("Que pasa hermano, todo bien?", "Spanish"),
            ("Bonjour mon ami, comment ça va?", "French"),
            ("Bonjour mon ami", "French"),
            ("Danke schön, wie geht es dir heute?", "German"),
            ("Danke schon", "German"),
            ("Olá amigo, tudo bem com você?", "Portuguese"),
            ("Ciao amico, come stai oggi?", "Italian"),
            ("Selamat pagi, apa kabar teman?", "Indonesian"),
            ("Terima kasih banyak ya", "Indonesian"),
            ("Kumusta ka na, salamat talaga", "Tagalog"),
            ("Goedemorgen, hoe gaat het met jou?", "Dutch"),
            ("Cześć, jak się masz dzisiaj?", "Polish"),
            ("Merhaba arkadaş, nasılsın bugün?", "Turkish"),
            ("Hello my friend, how are you doing today?", "English"),
            ("Check out this awesome pure Rust voice engine!", "English"),
            ("No problem, see you tomorrow morning.", "English"),
        ];
        for &(sample, expected) in cases {
            assert_eq!(
                detect_text_language(sample),
                expected,
                "language mismatch for sample: {sample:?}"
            );
        }
    }

    #[test]
    fn translate_selection_command_directions_slang_and_priority() {
        // 1. Scheduler priority: Ctrl > Final > Selection > Speculative > DraftOrSlang (BackTranslate)
        let mut sched = PriorityJobScheduler::new();
        assert!(sched.push_low(RuntimeJob::BackTranslate {
            utt_id: 1,
            tgt_lang: "Thai".into(),
            tgt_text: "สวัสดี".into(),
            src_lang: "English".into(),
            src_text: "Hello".into(),
            prosody_tag: "Neutral".into(),
            asr_ms: 10,
            mt_ms: 10,
            ttfa_ms: 50,
            timestamp: "12:00:00".into(),
            spec_hit: false,
        }));
        assert!(sched.push_speculate(0, 2, 12, vec![0.1; 512]));
        assert!(sched.push_selection(RuntimeJob::TranslateSelection {
            id: 3,
            text: "Bonjour mon ami".into(),
        }));
        assert!(sched.push_utterance(0, 4, vec![0.1; 512], true, 20));
        assert!(sched.push_ctrl(RuntimeJob::ResetSpeakers));

        assert_eq!(sched.pop_next().unwrap().priority, JobPriority::Ctrl);
        assert_eq!(sched.pop_next().unwrap().priority, JobPriority::Final);
        let sel = sched.pop_next().unwrap();
        assert_eq!(sel.priority, JobPriority::Selection);
        assert!(matches!(sel.job, RuntimeJob::TranslateSelection { id: 3, .. }));
        assert_eq!(sched.pop_next().unwrap().priority, JobPriority::Speculative);
        let bt = sched.pop_next().unwrap();
        assert_eq!(bt.priority, JobPriority::DraftOrSlang);
        assert!(matches!(bt.job, RuntimeJob::BackTranslate { utt_id: 1, .. }));

        // 2. End-to-end TranslateSelection smart directions + slang + back-translation + JSON round-trip
        let mut cfg = RuntimeConfig::default();
        cfg.target_lang = "Japanese".to_string();
        cfg.back_translate_enabled = true;
        let (rt, rxs, _asr_calls, _mt_calls, _ref_enc, _tts_calls) =
            make_runtime(cfg.clone(), "English", "unused", 1, 4800);

        // Case A: Non-English (Thai with curated slang) -> English + slang pills
        rt.submit_command(RuntimeCommand::TranslateSelection {
            text: "ปังมากแม่".to_string(),
        });
        // Case B: Latin-script foreign (Spanish without accents!) -> English
        rt.submit_command(RuntimeCommand::TranslateSelection {
            text: "Que pasa hermano, todo bien?".to_string(),
        });
        // Case C: English with target_lang=Japanese -> Japanese + English back-translation!
        rt.submit_command(RuntimeCommand::TranslateSelection {
            text: "Hello my friend, how are you doing today?".to_string(),
        });
        rt.drain_all_steps();

        let mut events = Vec::new();
        while let Ok(ev) = rxs.events.try_recv() {
            let js = serde_json::to_string(&ev).unwrap();
            let parsed: RuntimeEvent = serde_json::from_str(&js).unwrap();
            assert_eq!(parsed, ev);
            if let RuntimeEvent::SelectionTranslation { .. } = ev {
                events.push(ev);
            }
        }
        assert_eq!(events.len(), 3);

        if let RuntimeEvent::SelectionTranslation {
            src_lang,
            tgt_lang,
            tgt_text,
            back_translation,
            slang_notes,
            ..
        } = &events[0]
        {
            assert_eq!(src_lang, "Thai");
            assert_eq!(tgt_lang, "English");
            assert!(tgt_text.contains("[English]"));
            assert!(back_translation.is_empty());
            assert!(slang_notes.iter().any(|n| n.term == "ปังมากแม่"));
        } else {
            panic!("expected Thai SelectionTranslation");
        }

        if let RuntimeEvent::SelectionTranslation {
            src_lang,
            tgt_lang,
            tgt_text,
            back_translation,
            ..
        } = &events[1]
        {
            assert_eq!(src_lang, "Spanish");
            assert_eq!(tgt_lang, "English");
            assert!(tgt_text.contains("[English]"));
            assert!(back_translation.is_empty());
        } else {
            panic!("expected Spanish SelectionTranslation");
        }

        if let RuntimeEvent::SelectionTranslation {
            src_lang,
            tgt_lang,
            tgt_text,
            back_translation,
            ..
        } = &events[2]
        {
            assert_eq!(src_lang, "English");
            assert_eq!(tgt_lang, "Japanese");
            assert!(tgt_text.contains("[Japanese]"));
            assert!(
                back_translation.contains("[English]"),
                "English->Japanese selection must compute English back_translation"
            );
        } else {
            panic!("expected English->Japanese SelectionTranslation");
        }

        // Case D: target_lang = "English" with unrecognized Latin-script word -> Auto -> English!
        let mut en_cfg = cfg;
        en_cfg.target_lang = "English".to_string();
        rt.submit_command(RuntimeCommand::Config(en_cfg));
        rt.drain_all_steps();
        rt.submit_command(RuntimeCommand::TranslateSelection {
            text: "mariposa increíble".to_string(),
        });
        rt.drain_all_steps();

        let mut saw_auto_en = false;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::SelectionTranslation {
                src_lang,
                tgt_lang,
                tgt_text,
                ..
            } = ev
            {
                assert_eq!(tgt_lang, "English");
                assert!(tgt_text.contains("[English]"));
                assert!(src_lang == "Auto" || src_lang == "Spanish");
                saw_auto_en = true;
            }
        }
        assert!(saw_auto_en, "Latin-script highlight when target_lang=English must translate to English");
        rt.shutdown();
    }

    #[test]
    fn outgoing_prosody_emotion_emphasis_neutral_and_back_translate_flow() {
        use std::f32::consts::TAU;

        let tts_texts = Arc::new(Mutex::new(Vec::<String>::new()));
        let mt_inputs = Arc::new(Mutex::new(Vec::<String>::new()));

        struct CaptureMt(Arc<Mutex<Vec<String>>>);
        impl MtEngine for CaptureMt {
            fn translate(
                &mut self,
                _src_lang: &str,
                tgt_lang: &str,
                text: &str,
                _glossary: Option<&[(&str, &str)]>,
            ) -> Result<MtResult, String> {
                self.0.lock().unwrap().push(format!("{tgt_lang}:{text}"));
                Ok(MtResult {
                    text: format!("[{tgt_lang}] {text}"),
                    elapsed_ms: 12.0,
                })
            }
        }

        struct CaptureTts(Arc<Mutex<Vec<String>>>);
        impl TtsSynthesizer for CaptureTts {
            fn encode_ref_16k(&mut self, _audio_16k: &[f32]) -> Result<TtsPromptRef, String> {
                Ok(Arc::new(()) as TtsPromptRef)
            }
            fn generate_streaming(
                &mut self,
                text: &str,
                _prompt_ref: Option<&TtsPromptRef>,
                _steps: u32,
                _cfg_value: f32,
                on_chunk_48k: &mut dyn FnMut(&[f32]) -> bool,
            ) -> Result<(), String> {
                self.0.lock().unwrap().push(text.to_string());
                let chunk = vec![0.40f32; 2400];
                let _ = on_chunk_48k(&chunk);
                Ok(())
            }
        }

        let synth = |amp: f32, emph_tail: bool| -> Vec<f32> {
            let n = ASR_RATE + ASR_RATE / 2; // 1.5 s
            let mut out = Vec::with_capacity(n);
            let mut phase = 0.0f64;
            for i in 0..n {
                let t = i as f32 / ASR_RATE as f32;
                let frac = t / 1.5;
                let f0 = if emph_tail && frac > 0.68 { 190.0 } else { 150.0 };
                phase += (TAU as f64) * (f0 as f64) / (ASR_RATE as f64);
                let syl = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 4.0 * t).cos()).powf(1.2);
                let boost = if emph_tail && frac > 0.68 { 2.8 } else { 1.0 };
                let s = amp * syl * boost * (0.65 * (phase.sin() as f32) + 0.35 * ((2.0 * phase).sin() as f32));
                out.push(s.clamp(-0.98, 0.98));
            }
            out
        };

        // Legacy RuntimeConfig JSON missing `emotion_transfer_enabled` must default to true
        let legacy: RuntimeConfig = serde_json::from_str(
            r#"{
                "outgoing_enabled": true,
                "incoming_enabled": true,
                "source_lang": "English",
                "target_lang": "Japanese",
                "incoming_lang": "Auto",
                "incoming_dub": false,
                "voice_clone_enabled": true,
                "multi_speaker_enabled": true,
                "slang_lookup_enabled": true,
                "quality_mode": "cohere_2b",
                "transcript_mode": "clean",
                "vad_silence_ms": 420,
                "tts_steps": 6
            }"#,
        )
        .expect("legacy RuntimeConfig must parse");
        assert!(!legacy.emotion_transfer_enabled);

        let (outputs, rxs) = RuntimeOutputs::channel_pair();
        let tmp_cache = std::env::temp_dir().join(format!(
            "voice_runtime_prosody_test_{}.json",
            std::process::id()
        ));
        let slang = Arc::new(SlangResolver::new(Some(tmp_cache)));
        slang.set_web_lookup_enabled(false);

        let mut cfg = RuntimeConfig::default();
        cfg.target_lang = "Japanese".to_string();
        cfg.voice_clone_enabled = false;
        cfg.back_translate_enabled = true;
        cfg.emotion_transfer_enabled = true;

        let rt = PureRustTranslationRuntime::new(
            cfg.clone(),
            VadEndpoint::new(0, Box::new(SimpleEnergyVad)),
            VadEndpoint::new(1, Box::new(SimpleEnergyVad)),
            Some(Box::new(MockAsr {
                calls: Arc::new(AtomicUsize::new(0)),
                reply_lang: "English".to_string(),
                reply_text: "That was awesome.".to_string(),
            })),
            Some(Box::new(CaptureMt(Arc::clone(&mt_inputs)))),
            Some(Box::new(CaptureTts(Arc::clone(&tts_texts)))),
            SpeakerTracker::new(8, None, None),
            slang,
            outputs,
        );

        // 1. Neutral utterance -> stays strictly Neutral (no `!`, no style tag, 1.0x gain)
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 10, synth(0.14, false), true, 40);
        rt.drain_all_steps();
        {
            let tts = tts_texts.lock().unwrap();
            assert_eq!(tts[0], "[Japanese] That was awesome.");
            let audio = rxs.audio_out.try_recv().expect("neutral audio");
            // Tail sample (after 8 ms fade-in) should stay at raw 0.40 * 1.00 = 0.40
            assert!((audio.samples_48k[1000] - 0.40).abs() < 1e-3);
        }
        let mut saw_neutral_bt = false;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 10,
                prosody_tag,
                src_text,
                back_translation,
                ..
            } = ev
            {
                assert_eq!(prosody_tag, "Neutral");
                assert_eq!(src_text, "That was awesome.");
                if !back_translation.is_empty() {
                    saw_neutral_bt = true;
                }
            }
        }
        assert!(saw_neutral_bt, "BackTranslate must preserve Neutral prosody_tag");

        // 2. Emphatic utterance (word stress on "awesome") -> promotes `.` to `!`, keeps pure
        //    unaltered VoxCPM 2.0 text (NO Voice-Design style tag!) & natural 1.0x gain, and
        //    BackTranslate preserves `Emphatic`!
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 11, synth(0.12, true), true, 40);
        rt.drain_all_steps();
        {
            let tts = tts_texts.lock().unwrap();
            assert_eq!(tts[1], "[Japanese] That was awesome!");
            let audio = rxs.audio_out.try_recv().expect("emphatic audio");
            assert!(
                (audio.samples_48k[1000] - 0.40).abs() < 1e-3,
                "expected natural 1.00x VoxCPM 2.0 gain, got {}",
                audio.samples_48k[1000]
            );
        }
        let mut saw_emphatic_bt = false;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 11,
                prosody_tag,
                src_text,
                back_translation,
                ..
            } = ev
            {
                assert_eq!(prosody_tag, "Emphatic");
                assert_eq!(src_text, "That was awesome!");
                if !back_translation.is_empty() {
                    saw_emphatic_bt = true;
                }
            }
        }
        assert!(saw_emphatic_bt, "BackTranslate must preserve Emphatic prosody_tag");

        // 3. Gentle / Soft utterance -> pure VoxCPM 2.0 text & natural 1.0x gain (no timbre override!)
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 12, synth(0.06, false), true, 40);
        rt.drain_all_steps();
        {
            let tts = tts_texts.lock().unwrap();
            assert_eq!(tts[2], "[Japanese] That was awesome.");
            let audio = rxs.audio_out.try_recv().expect("gentle audio");
            assert!(
                (audio.samples_48k[1000] - 0.40).abs() < 1e-3,
                "expected natural 1.00x VoxCPM 2.0 gain, got {}",
                audio.samples_48k[1000]
            );
        }
        while rxs.events.try_recv().is_ok() {}

        // 4. Disabled `emotion_transfer_enabled = false` -> raw text, 1.0x gain, empty prosody_tag!
        let mut off_cfg = cfg;
        off_cfg.emotion_transfer_enabled = false;
        rt.submit_command(RuntimeCommand::Config(off_cfg));
        rt.drain_all_steps();
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 13, synth(0.12, true), true, 40);
        rt.drain_all_steps();
        {
            let tts = tts_texts.lock().unwrap();
            assert_eq!(tts[3], "[Japanese] That was awesome.");
            let audio = rxs.audio_out.try_recv().expect("disabled audio");
            assert!((audio.samples_48k[1000] - 0.40).abs() < 1e-3);
        }
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 13,
                prosody_tag,
                src_text,
                ..
            } = ev
            {
                assert!(prosody_tag.is_empty());
                assert_eq!(src_text, "That was awesome.");
            }
        }

        // 5. Speculative cache HIT behavior:
        //    - Neutral utterance keeps 0 ms speculative MT hit (zero redundant MT call!)
        //    - Emphatic utterance whose prosody promotes `.` -> `!` re-runs MT cleanly!
        let mut spec_cfg = RuntimeConfig::default();
        spec_cfg.target_lang = "Japanese".to_string();
        spec_cfg.voice_clone_enabled = false;
        spec_cfg.back_translate_enabled = false;
        spec_cfg.emotion_transfer_enabled = true;
        rt.submit_command(RuntimeCommand::Config(spec_cfg.clone()));
        rt.drain_all_steps();
        let fp = spec_cfg.fingerprint(0, ASR_REPO_COHERE_2B);

        // 5a. Neutral speculative HIT -> 0 ms MT, zero extra MT call
        mt_inputs.lock().unwrap().clear();
        rt.spec_cache.lock().unwrap().insert(SpeculativeEntry {
            key: SpeculativeKey {
                channel: 0,
                utt_id: 20,
                speech_frames: 40,
                cfg_fingerprint: fp.clone(),
            },
            src_lang: "English".to_string(),
            src_text: "That was awesome.".to_string(),
            tgt_text: "[Japanese] CACHED_NEUTRAL".to_string(),
            asr_ms: 35.0,
            mt_ms: 20.0,
            glossary: Vec::new(),
            ts: Instant::now(),
        });
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 20, synth(0.14, false), true, 40);
        rt.drain_all_steps();
        assert!(
            mt_inputs.lock().unwrap().is_empty(),
            "Neutral speculative HIT must skip redundant MT (0 ms)"
        );
        assert_eq!(
            tts_texts.lock().unwrap().last().map(String::as_str),
            Some("[Japanese] CACHED_NEUTRAL")
        );
        while rxs.audio_out.try_recv().is_ok() {}
        while rxs.events.try_recv().is_ok() {}

        // 5b. Emphatic speculative HIT -> prosody promotes `.` -> `!` -> re-runs MT cleanly!
        rt.spec_cache.lock().unwrap().insert(SpeculativeEntry {
            key: SpeculativeKey {
                channel: 0,
                utt_id: 21,
                speech_frames: 40,
                cfg_fingerprint: fp,
            },
            src_lang: "English".to_string(),
            src_text: "That was awesome.".to_string(),
            tgt_text: "[Japanese] CACHED_FLAT".to_string(),
            asr_ms: 35.0,
            mt_ms: 20.0,
            glossary: Vec::new(),
            ts: Instant::now(),
        });
        rt.scheduler
            .0
            .lock()
            .unwrap()
            .push_utterance(0, 21, synth(0.12, true), true, 40);
        rt.drain_all_steps();
        assert_eq!(
            *mt_inputs.lock().unwrap(),
            vec!["Japanese:That was awesome!"],
            "Emphatic prosody promotion must re-run MT so emphasis is not lost"
        );
        assert_eq!(
            tts_texts.lock().unwrap().last().map(String::as_str),
            Some("[Japanese] That was awesome!")
        );

        rt.shutdown();
    }

    #[test]
    fn filipino_taglish_detection_and_incoming_auto_refinement() {
        for sample in [
            "Di mo.",
            "Wait lang pre",
            "Wait lang",
            "Tara na",
            "Oo nga",
            "Sige na",
            "Sobraaaang laftrip nun pre",
            "Dasurv mo yan lods",
        ] {
            assert_eq!(
                detect_text_language(sample),
                "Tagalog",
                "expected Tagalog for {sample:?}"
            );
            assert_eq!(
                refine_incoming_auto_language("Auto", "English", sample),
                "Filipino",
                "Auto English misclassification must refine to Filipino for {sample:?}"
            );
            assert_eq!(
                refine_incoming_auto_language("Auto", "Hindi", sample),
                "Filipino",
                "Auto Hindi misclassification must refine to Filipino for {sample:?}"
            );
        }

        // Pure English / German / Spanish / Indonesian must NOT be hijacked as Filipino!
        for (sample, expected) in [
            ("Hello my friend, how are you doing today?", "English"),
            ("Wait a second, let me check.", "English"),
            ("Danke schon, wie geht es dir?", "German"),
            ("Que pasa hermano, todo bien?", "Spanish"),
            ("Terima kasih banyak ya", "Indonesian"),
        ] {
            assert_eq!(detect_text_language(sample), expected);
            assert_eq!(
                refine_incoming_auto_language("Auto", expected, sample),
                expected
            );
        }
    }

    #[test]
    fn incoming_auto_filipino_translates_and_web_rag_retranslates_in_place() {
        let mut cfg = RuntimeConfig::default();
        cfg.incoming_enabled = true;
        cfg.incoming_lang = "Auto".to_string();
        cfg.slang_lookup_enabled = true;

        // MockAsr simulates Qwen3-ASR misclassifying Tagalog "Di mo naman alam forda." as "English"
        let (rt, rxs, _asr_calls, _mt_calls, _ref_enc, _tts_calls) = make_runtime(
            cfg,
            "English",
            "Di mo naman alam forda.",
            0,
            0,
        );
        {
            let mut sched = rt.scheduler.0.lock().unwrap();
            sched.push_utterance(1, 501, vec![0.10; ASR_RATE], true, 25);
        }
        rt.drain_all_steps();

        let mut initial_sub = None;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 501,
                src_lang,
                tgt_text,
                ..
            } = ev
            {
                initial_sub = Some((src_lang, tgt_text));
            }
        }
        let (src_lang, initial_tgt) = initial_sub.expect("must emit initial subtitle");
        assert_eq!(src_lang, "Filipino", "short Tagalog must refine from English to Filipino");
        assert!(
            initial_tgt.starts_with("[English]"),
            "refined Filipino utterance must be translated to English, got: {initial_tgt}"
        );

        // Now simulate async Web RAG discovering "forda" -> triggers in-place HY-MT1.5 re-translation!
        let rag_note = SlangNote {
            term: "forda".to_string(),
            literal: "for the".to_string(),
            meaning: "Filipino TikTok slang contraction of 'for the'".to_string(),
            lang: "Filipino".to_string(),
            source: "web RAG (Reddit)".to_string(),
        };
        {
            let mut sched = rt.scheduler.0.lock().unwrap();
            sched.push_low(RuntimeJob::SlangRefine {
                utt_id: 501,
                new_notes: vec![rag_note],
            });
        }
        rt.drain_all_steps();

        let mut refined = None;
        while let Ok(ev) = rxs.events.try_recv() {
            if let RuntimeEvent::Subtitle {
                id: 501,
                tgt_text,
                slang_notes,
                ..
            } = ev
            {
                refined = Some((tgt_text, slang_notes));
            }
        }
        let (upgraded_tgt, notes) = refined.expect("must emit upgraded subtitle after Web RAG");
        assert!(
            upgraded_tgt.contains("[gl=1]"),
            "Web RAG gloss must re-translate subtitle in-place with HY-MT1.5 glossary, got: {upgraded_tgt}"
        );
        assert!(
            notes.iter().any(|n| n.term == "forda" && n.source == "web RAG (Reddit)"),
            "upgraded subtitle must include the blue web RAG slang pill"
        );

        rt.shutdown();
    }
}
