//! Persistent settings (%APPDATA%\Voice\settings.json) and the "Start with Windows" switch.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::denoise::Model;

fn default_transcript_mode() -> String {
    "clean".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranslationSettings {
    /// Master switch for Live Voice Translation (starts/stops the local GPU engine).
    pub enabled: bool,
    /// Outgoing: capture your cleaned mic, translate to target_lang, clone your voice -> VB-CABLE.
    pub outgoing_enabled: bool,
    /// Incoming: capture speakers/headphone loopback -> translate to English subtitles.
    pub incoming_enabled: bool,
    /// Your spoken language ("Auto" or language name like "English").
    pub source_lang: String,
    /// Language your cloned voice speaks into Discord/apps.
    pub target_lang: String,
    /// Incoming speaker language ("Auto" detects any language -> English).
    pub incoming_lang: String,
    /// Incoming capture mode: "app" (Win11 Per-App Process Loopback, zero self-echo)
    /// or "device" (Normal Mode: speakers/headset loopback).
    pub incoming_mode: String,
    /// Target app executable when incoming_mode == "app":
    /// None = All Apps (excluding Voice.exe so Hear myself/preview never loops!),
    /// Some("Discord.exe") = ONLY that app's process tree!
    pub incoming_app: Option<String>,
    /// Render device id to loopback-capture in Normal Mode (None = Windows default output).
    pub incoming_device: Option<String>,
    pub incoming_device_name: Option<String>,
    /// When true, Discord hears only your cloned translated voice (not raw English + translation).
    pub mute_raw_while_translating: bool,
    /// Play your own cloned translated speech in your headphones too (for testing / monitoring).
    pub hear_translated_out: bool,
    /// Also speak incoming English translation aloud in headphones (in addition to subtitles).
    pub incoming_dub_enabled: bool,
    /// Use your own voice automatically for zero-shot voice cloning (true = auto-clone your voice).
    pub voice_clone_enabled: bool,
    /// Distinguish multiple incoming voices (Speaker 1, Speaker 2, ...) via CAM++ ONNX diarizer.
    pub multi_speaker_enabled: bool,
    /// Highlight & explain incoming slang in blue (with non-blocking live web lookup).
    pub slang_lookup_enabled: bool,
    /// Back-translate outgoing translated speech back into English for verification (0 ms added voice latency).
    #[serde(default = "default_true")]
    pub back_translate_enabled: bool,
    /// Translate text highlighted anywhere on Windows via mouse drag/multi-click or Alt+T hotkey.
    #[serde(default = "default_true")]
    pub selection_translate_enabled: bool,
    /// Optional: preserve vocal emphasis/question punctuation (`!` / `?`) without altering VoxCPM 2.0 voice timbre.
    #[serde(default)]
    pub emotion_transfer_enabled: bool,
    /// Path to your voice reference WAV (defaults to %APPDATA%\Voice\voice_clone_ref.wav).
    pub voice_ref_path: Option<String>,
    /// Speech recognition engine: "cohere_2b" (Cohere Transcribe 2.0 2B, default),
    /// "cohere_nano" (Cohere Transcribe 2.0 Nano 450M),
    /// "accurate" (Qwen3-ASR-1.7B, 30 langs), or "balanced" (Qwen3-ASR-0.6B).
    pub quality_mode: String,
    /// Cohere Transcribe 2.0 transcript style: "clean" (removes fillers) or "verbatim" (keeps fillers).
    #[serde(default = "default_transcript_mode")]
    pub transcript_mode: String,
    /// Pause length (ms) before finalizing an utterance (250..=900 ms).
    pub vad_silence_ms: u32,
    /// VoxCPM2 diffusion steps (5..=10; lower = lower latency, higher = finer detail).
    pub tts_steps: u32,
    /// Show the always-on-top floating subtitle overlay window.
    pub overlay_enabled: bool,
    /// Floating overlay font size (14..=28).
    pub overlay_font_size: f32,
    /// Floating overlay background opacity (0.35..=0.98).
    pub overlay_opacity: f32,
}

impl Default for TranslationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            outgoing_enabled: true,
            incoming_enabled: true,
            source_lang: "Auto".to_string(),
            target_lang: "Thai".to_string(),
            incoming_lang: "Auto".to_string(),
            incoming_mode: "app".to_string(),
            incoming_app: None,
            incoming_device: None,
            incoming_device_name: None,
            mute_raw_while_translating: true,
            hear_translated_out: false,
            incoming_dub_enabled: false,
            voice_clone_enabled: true,
            multi_speaker_enabled: true,
            slang_lookup_enabled: true,
            back_translate_enabled: true,
            selection_translate_enabled: true,
            emotion_transfer_enabled: false,
            voice_ref_path: None,
            quality_mode: "cohere_2b".to_string(),
            transcript_mode: default_transcript_mode(),
            vad_silence_ms: 420,
            tts_steps: 6,
            overlay_enabled: false,
            overlay_font_size: 18.0,
            overlay_opacity: 0.85,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Microphone endpoint id. None = follow the Windows default microphone.
    pub input_device: Option<String>,
    /// Display names remembered with the ids, so a re-plugged device (new id) is found again.
    pub input_device_name: Option<String>,
    pub output_device_name: Option<String>,
    pub monitor_device_name: Option<String>,
    /// Where the cleaned voice is sent (VB-CABLE's "CABLE Input"). None = not chosen yet.
    pub output_device: Option<String>,
    pub clean_enabled: bool,
    /// Optional clarity chain (tone balance, de-esser, steady volume). Off by default.
    pub enhance: bool,
    /// Learned Enhance leveler gain for your voice (dB).
    pub enhance_gain_db: f32,
    /// 0..=100 %
    pub strength: f32,
    pub monitor_enabled: bool,
    /// "Hear myself" device. None = follow the Windows default output.
    pub monitor_device: Option<String>,
    /// 0..=200 %
    pub monitor_volume: f32,
    pub model: Model,
    pub start_minimized: bool,
    pub close_to_tray: bool,
    /// True once the output was auto-selected (so we never override a later manual "None").
    pub output_initialised: bool,
    /// Live voice translation & subtitles settings.
    pub translation: TranslationSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            input_device: None,
            input_device_name: None,
            output_device_name: None,
            monitor_device_name: None,
            output_device: None,
            clean_enabled: true,
            enhance: false,
            enhance_gain_db: 0.0,
            strength: 100.0,
            monitor_enabled: false,
            monitor_device: None,
            monitor_volume: 100.0,
            model: Model::LowLatency,
            start_minimized: false,
            close_to_tray: true,
            output_initialised: false,
            translation: TranslationSettings::default(),
        }
    }
}

pub fn app_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let d = base.join("Voice");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn default_voice_ref_path() -> PathBuf {
    app_dir().join("voice_clone_ref.wav")
}

fn settings_path() -> PathBuf {
    app_dir().join("settings.json")
}

impl Settings {
    pub fn load() -> Self {
        let path = settings_path();
        match std::fs::read_to_string(&path) {
            // Tolerate a UTF-8 byte-order mark (Notepad and PowerShell sometimes add one).
            Ok(s) => match serde_json::from_str::<Settings>(s.trim_start_matches('\u{feff}')) {
                Ok(mut v) => {
                    // The look-ahead model is no longer offered (it could swallow the start of a
                    // sentence after silence); older settings files are moved over.
                    v.model = Model::LowLatency;
                    v.strength = v.strength.clamp(0.0, 100.0);
                    v.monitor_volume = v.monitor_volume.clamp(0.0, 200.0);
                    v.translation.vad_silence_ms = v.translation.vad_silence_ms.clamp(220, 1200);
                    v.translation.tts_steps = v.translation.tts_steps.clamp(4, 12);
                    v.translation.overlay_font_size = v.translation.overlay_font_size.clamp(13.0, 30.0);
                    v.translation.overlay_opacity = v.translation.overlay_opacity.clamp(0.35, 0.98);
                    if !matches!(
                        v.translation.quality_mode.as_str(),
                        "cohere_2b" | "cohere_nano" | "accurate" | "balanced"
                    ) {
                        v.translation.quality_mode = "cohere_2b".to_string();
                    }
                    if !matches!(v.translation.transcript_mode.as_str(), "clean" | "verbatim") {
                        v.translation.transcript_mode = default_transcript_mode();
                    }
                    v
                }
                Err(e) => {
                    // Keep the broken file for inspection instead of silently overwriting it.
                    let _ = std::fs::rename(&path, path.with_extension("json.bad"));
                    log::warn!("settings.json unreadable ({e}); kept it as settings.json.bad, using defaults");
                    Settings::default()
                }
            },
            Err(_) => Settings::default(),
        }
    }

    /// Atomic durable save: write + fsync a temp file, then rename over the old one.
    pub fn save(&self) {
        use std::io::Write;
        let p = settings_path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = p.with_extension("json.tmp");
        match serde_json::to_string_pretty(self) {
            Ok(s) => {
                let write_res = (|| -> std::io::Result<()> {
                    let mut f = std::fs::File::create(&tmp)?;
                    f.write_all(s.as_bytes())?;
                    f.sync_all()?;
                    Ok(())
                })();
                match write_res {
                    Ok(()) => {
                        if let Err(e) = std::fs::rename(&tmp, &p) {
                            log::warn!("saving settings (rename): {e}");
                            let _ = std::fs::remove_file(&tmp);
                        }
                    }
                    Err(e) => {
                        log::warn!("saving settings (write): {e}");
                        let _ = std::fs::remove_file(&tmp);
                    }
                }
            }
            Err(e) => log::warn!("serialising settings: {e}"),
        }
    }
}

// ---- Start with Windows (HKCU\Software\Microsoft\Windows\CurrentVersion\Run, per user only) ----

use windows::core::{w, PCWSTR};
use windows::Win32::System::Registry::{
    RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW, HKEY,
    HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ,
};

const RUN_KEY: PCWSTR = w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
const RUN_NAME: PCWSTR = w!("Voice (Clean Mic)");

fn run_command() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    Some(format!("\"{}\" --tray", exe.display()))
}

pub fn autostart_enabled() -> bool {
    unsafe {
        let mut key = HKEY::default();
        if RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, None, KEY_READ, &mut key).is_err() {
            return false;
        }
        let mut buf = [0u16; 1024];
        let mut len = (buf.len() * 2) as u32;
        let ok = RegQueryValueExW(key, RUN_NAME, None, None, Some(buf.as_mut_ptr() as *mut u8), Some(&mut len)).is_ok();
        let _ = RegCloseKey(key);
        if !ok {
            return false;
        }
        let s = String::from_utf16_lossy(&buf[..(len as usize / 2)]);
        let s = s.trim_end_matches('\0');
        // Only "on" if it points at this exe (the folder may have been moved).
        run_command().is_some_and(|c| c.eq_ignore_ascii_case(s))
    }
}

pub fn set_autostart(on: bool) -> windows::core::Result<()> {
    unsafe {
        let mut key = HKEY::default();
        RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, None, KEY_SET_VALUE, &mut key).ok()?;
        let r = if on {
            let cmd = run_command().unwrap_or_default();
            let wide: Vec<u16> = cmd.encode_utf16().chain(Some(0)).collect();
            let bytes = std::slice::from_raw_parts(wide.as_ptr() as *const u8, wide.len() * 2);
            RegSetValueExW(key, RUN_NAME, None, REG_SZ, Some(bytes)).ok()
        } else {
            let r = RegDeleteValueW(key, RUN_NAME);
            if r.is_err() && r.0 != 2 {
                r.ok() // ERROR_FILE_NOT_FOUND (2) = already off
            } else {
                Ok(())
            }
        };
        let _ = RegCloseKey(key);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_defaults_and_legacy_json_compat() {
        let def = Settings::default();
        assert_eq!(def.translation.quality_mode, "cohere_2b");
        assert_eq!(def.translation.transcript_mode, "clean");
        assert!(def.translation.back_translate_enabled);
        assert!(def.translation.selection_translate_enabled);
        assert!(!def.translation.emotion_transfer_enabled);

        let legacy = r#"{"translation":{"enabled":true,"quality_mode":"accurate","source_lang":"English"}}"#;
        let parsed: Settings = serde_json::from_str(legacy).expect("legacy settings.json must parse");
        assert!(parsed.translation.enabled);
        assert_eq!(parsed.translation.quality_mode, "accurate");
        assert_eq!(parsed.translation.transcript_mode, "clean");
        assert_eq!(parsed.translation.source_lang, "English");
        assert!(
            parsed.translation.back_translate_enabled,
            "legacy settings.json missing back_translate_enabled must default to true"
        );
        assert!(
            parsed.translation.selection_translate_enabled,
            "legacy settings.json missing selection_translate_enabled must default to true"
        );
        assert!(
            !parsed.translation.emotion_transfer_enabled,
            "legacy settings.json missing emotion_transfer_enabled must default to false (pure VoxCPM 2.0 cloning)"
        );

        let disabled = r#"{"translation":{"back_translate_enabled":false,"selection_translate_enabled":false,"emotion_transfer_enabled":true}}"#;
        let parsed_off: Settings = serde_json::from_str(disabled).expect("explicit values must parse");
        assert!(!parsed_off.translation.back_translate_enabled);
        assert!(!parsed_off.translation.selection_translate_enabled);
        assert!(parsed_off.translation.emotion_transfer_enabled);
    }
}
