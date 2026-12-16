//! 100% Pure-Rust Zero-Python Live Voice Translation Runtime (`voice_runtime`).
//!
//! Complete feature-parity port of `translator/worker.py` and `translator/slang_lookup.py`
//! built directly on top of [`voice_ai`] and [`voice_nemotron`]:
//!
//! - [`slang`]: Curated multilingual slang glossaries (Thai, French, Japanese, Korean, Spanish,
//!   Chinese, Cantonese, Indonesian, Tagalog, Hindi, English — keeping the English bogus-slang
//!   purge), schema-v3 `%APPDATA%\Voice\slang_cache.json` disk cache, and non-blocking `ureq`
//!   multi-source HTTPS web lookup (tooltip-only; never poisons HY-MT1.5 terminology glossaries).
//! - [`vad`]: Streaming [`vad::VadEndpoint`] on top of [`voice_ai::vad_diar::SileroVad`] with
//!   256 ms pre-roll, hysteresis (`start=0.45`, `keep=0.25`), Soft-AGC (up to +15.5 dB), Layer 1
//!   Acoustic Speaker-Bleed Shield, adaptive fast-trail endpointing (`320 ms` mic / `352 ms`
//!   incoming), smart run-on monologue valley splitter (`5.3s` soft / `6.9s` hard), ~900 ms drafts,
//!   and Smart Early-Trigger Speculation (`speech_frames >= 12` & `clean_silence_frames == 5`).
//! - [`codeswitch`]: Non-Latin script detection, foreign-Latin code-switch detection
//!   (Spanglish / Franglais / Denglish / Taglish / Indoglish), phonetic loanword recovery
//!   (Hinglish / Japanglish / Konglish), hallucination/grunt filtering, duplicate segment overlap
//!   suppression, and fast Cohere Transcribe 2.0 auto-language detection.
//! - [`speakers`]: [`speakers::SpeakerTracker`] combining [`voice_nemotron::Nemotron3Diarizer`]
//!   non-overlapping turn resolution + [`voice_ai::vad_diar::CamPlusPlusExtractor`] 512-dim
//!   voiceprint re-ID and sliding-window fallback, plus [`speakers::AcousticBleedShield`] Layers
//!   1–3 (far-end RMS, transcript overlap dedup, CAM++ voiceprint rejection).
//! - [`engine`]: Full in-process [`engine::PureRustTranslationRuntime`] orchestrator with clean
//!   pluggable [`engine::TtsSynthesizer`] (`encode_ref_16k`, `generate_streaming`),
//!   [`engine::AsrEngine`], and [`engine::MtEngine`] traits, priority GPU job scheduler
//!   (`Ctrl > Final > Speculative > Draft/Slang`, fair-turn double-TTS yielding, mid-TTS incoming
//!   preemption), speculative HIT/MISS cache, in-RAM auto voice-clone reference accumulator
//!   (zero plaintext WAV written to disk), and 1-for-1 typed [`engine::RuntimeConfig`] /
//!   [`engine::RuntimeEvent`] structs matching `src/translator.rs`.

pub mod codeswitch;
pub mod engine;
pub mod gpu_loader;
pub mod hf_hub;
pub mod prosody;
pub mod slang;
pub mod speakers;
pub mod vad;

pub use codeswitch::{
    build_hymt_translation_prompt, detect_cohere_language, format_asr_display_name,
    has_foreign_latin_code_switch, has_non_latin_script, is_hallucination_or_empty,
    needs_mixed_to_english_translation, parse_qwen_asr, recover_codeswitch_loanwords,
    segment_text_overlap,
};
pub use engine::{
    decode_wav_bytes_to_16k_mono, detect_text_language, encode_wav_pcm16_16k_bytes,
    polish_tts_chunk, preprocess_ref_audio_16k, AsrEngine, AsrResult, AutoVoiceRefAccumulator,
    JobPriority, ModelLoader, MtEngine, MtResult, PriorityJobScheduler,
    PureRustTranslationRuntime, RuntimeAudioChunk, RuntimeCommand, RuntimeConfig, RuntimeEvent,
    RuntimeOutputs, RuntimeReceivers, SpeculationStats, TtsPromptRef, TtsSynthesizer,
};
pub use gpu_loader::{GpuLoaderConfig, GpuModelLoader, TtsLoaderFn};
pub use hf_hub::{
    default_voice_models_dir, hf_cache_repo_folder, is_allowed_hf_download_url,
    voice_model_repo_folder, DownloadProgress, HfHubClient, HfHubError, ModelManifest,
    MANIFEST_CAMPP_LM, MANIFEST_COHERE_2B, MANIFEST_COHERE_NANO, MANIFEST_HYMT_1_5,
    MANIFEST_NEMOTRON3, MANIFEST_QWEN3_ASR_0_6B, MANIFEST_QWEN3_ASR_1_7B, MANIFEST_VOXCPM2,
};
pub use prosody::{
    align_emphasized_word, analyze_clip_metrics_16k, apply_prosody_gain_and_polish,
    apply_prosody_to_source_text, format_voxcpm_styled_text, ProsodyAnalysis, ProsodyStyle,
    ProsodyTracker,
};
pub use slang::{SlangNote, SlangResolver, SLANG_CACHE_SCHEMA_VERSION};
pub use speakers::{
    AcousticBleedShield, SpeakerProfile, SpeakerTracker, TurnSegmenter, VoiceprintExtractor,
};
pub use vad::{
    SileroVadDetector, VadDetector, VadEndpoint, VadLiveState, VadOutput, ASR_RATE,
    EMBEDDED_SILERO_VAD_ONNX, PRE_ROLL_FRAMES, VAD_WINDOW,
};
