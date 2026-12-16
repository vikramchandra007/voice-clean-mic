//! 100% Pure-Rust Live Acoustic Prosody, Pitch (YIN F0), Emphasis & Speaking-Pace Analyzer.
//!
//! Runs in `< 1 ms` on CPU over a finalized 16 kHz mono utterance and tracks a per-user adaptive
//! neutral baseline (`ProsodyTracker`) so deep/high voices and quiet/loud microphones calibrate
//! automatically without manual setup.
//!
//! Drives VoxCPM2's native Controllable Voice Cloning (`"(style description)<target_text>"`)
//! with our already-cached `CachedRefPrefixGpu` — **0 MB extra VRAM**, **0 ms cold load**, and
//! **strict Neutral preservation** when the user speaks neutrally.

use serde::{Deserialize, Serialize};

use crate::vad::ASR_RATE;

/// Analysis frame window: 25 ms at 16 kHz (`400` samples).
pub const PROSODY_WIN_SAMPLES: usize = (ASR_RATE * 25) / 1000; // 400
/// Analysis frame hop: 10 ms at 16 kHz (`160` samples, 100 frames/sec).
pub const PROSODY_HOP_SAMPLES: usize = (ASR_RATE * 10) / 1000; // 160
/// Minimum F0 pitch tracked by YIN (Hz).
pub const YIN_MIN_F0_HZ: f32 = 75.0;
/// Maximum F0 pitch tracked by YIN (Hz).
pub const YIN_MAX_F0_HZ: f32 = 420.0;

const YIN_MIN_TAU: usize = 38; // 16000 / 420 = 38.1
const YIN_MAX_TAU: usize = 214; // 16000 / 75  = 213.3
const YIN_INTEG_WIN: usize = 200; // 12.5 ms integration window -> needs 414 samples (~25.9 ms)

/// English short stopwords skipped when aligning acoustic word-stress peaks onto content words.
const STRESS_STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "by", "for", "with", "it", "its", "that", "this", "these", "those", "i", "you",
    "he", "she", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "our",
    "their", "and", "or", "but", "so", "as", "if", "do", "did", "does", "has", "had", "have",
    "from", "into", "about", "up", "out", "of", "at", "just", "there", "here", "then", "than",
];

/// Classified vocal delivery style inferred from live outgoing speech acoustics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProsodyStyle {
    /// Calm, baseline conversational delivery — preserved strictly neutral with zero artificial `!`.
    Neutral,
    /// Noticeable local word stress (e.g. *"That was AWESOME!"*).
    Emphatic,
    /// High overall energy + elevated pitch + wide pitch expressiveness.
    Excited,
    /// Noticeably softer volume with calm, steady pitch contour.
    Gentle,
    /// Elevated loudness paired with noticeably faster speaking cadence.
    Urgent,
    /// Slower, steady, measured speaking cadence.
    Deliberate,
    /// Clear rising tail intonation or explicit question punctuation.
    Questioning,
}

impl ProsodyStyle {
    /// Compact UI badge label shown on outgoing subtitles (`"Neutral"`, `"Emphatic"`, `"Excited"`,
    /// `"Soft"`, `"Urgent"`, `"Deliberate"`, `"Curious"`).
    pub fn ui_label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral",
            Self::Emphatic => "Emphatic",
            Self::Excited => "Excited",
            Self::Gentle => "Soft",
            Self::Urgent => "Urgent",
            Self::Deliberate => "Deliberate",
            Self::Questioning => "Curious",
        }
    }

    /// Always returns `None` so VoxCPM 2.0 never injects parenthesized Voice-Design `(style tone)`
    /// prefixes — those prefixes activate VoxCPM2's Voice-Design prior and override the user's
    /// cloned speaker timbre. Keeping pure unaltered target text preserves 100% authentic VoxCPM 2.0
    /// voice cloning while letting VoxCPM2's context-aware synthesis express natural punctuation.
    pub fn voxcpm_tag(self) -> Option<&'static str> {
        None
    }

    /// Always returns `1.00` so cloned VoxCPM 2.0 speech keeps natural volume without theatrical
    /// gain spikes.
    pub fn output_gain(self) -> f32 {
        1.00
    }
}

/// Complete acoustic prosody & emphasis measurements extracted from a 16 kHz utterance.
#[derive(Clone, Debug, PartialEq)]
pub struct ProsodyAnalysis {
    pub style: ProsodyStyle,
    /// Overall RMS loudness across active speech frames (dBFS).
    pub rms_db: f32,
    /// Median voiced/active frame loudness (dBFS).
    pub median_voiced_db: f32,
    /// 90th-percentile voiced/active frame loudness (dBFS).
    pub p90_voiced_db: f32,
    /// 95th-percentile voiced/active frame loudness (dBFS).
    pub p95_voiced_db: f32,
    /// Local emphasis spike: `p95_voiced_db - median_voiced_db` (dB).
    pub peak_emphasis_db: f32,
    /// Normalized position (`0.0..=1.0`) within active speech where peak energy+F0 stress occurred.
    pub peak_pos_frac: f32,
    /// Median voiced fundamental frequency F0 (Hz), or `0.0` if no voiced frames detected.
    pub median_f0_hz: f32,
    /// Pitch expressiveness: interquartile range (`p75 - p25`) of voiced F0 in semitones.
    pub f0_iqr_semitones: f32,
    /// Peak F0 prominence (`p95 - median`) in semitones.
    pub peak_f0_semitones: f32,
    /// Local F0 jump (in semitones above utterance median) around the energy stress peak.
    pub local_peak_f0_semitones: f32,
    /// Tail intonation slope (last 25% vs preceding 50% voiced F0) in semitones (+ = rising).
    pub tail_slope_semitones: f32,
    /// Estimated voiced syllable-nucleus rate (syllables/sec).
    pub syllable_rate: f32,
    /// Loudness delta relative to user's adaptive neutral baseline (dB).
    pub delta_db: f32,
    /// Pitch delta relative to user's adaptive neutral baseline (semitones).
    pub delta_f0_semitones: f32,
    /// Speaking rate ratio relative to user's adaptive neutral baseline (`1.0` = normal).
    pub rate_ratio: f32,
    /// Active speech duration in seconds.
    pub active_duration_s: f32,
    /// Number of voiced frames with valid YIN F0 estimates.
    pub voiced_frames: usize,
    /// Content word aligned with peak vocal stress when `style` is `Emphatic` or `Excited`.
    pub emphasized_word: Option<String>,
}

impl Default for ProsodyAnalysis {
    fn default() -> Self {
        Self {
            style: ProsodyStyle::Neutral,
            rms_db: -60.0,
            median_voiced_db: -60.0,
            p90_voiced_db: -60.0,
            p95_voiced_db: -60.0,
            peak_emphasis_db: 0.0,
            peak_pos_frac: 0.5,
            median_f0_hz: 0.0,
            f0_iqr_semitones: 0.0,
            peak_f0_semitones: 0.0,
            local_peak_f0_semitones: 0.0,
            tail_slope_semitones: 0.0,
            syllable_rate: 0.0,
            delta_db: 0.0,
            delta_f0_semitones: 0.0,
            rate_ratio: 1.0,
            active_duration_s: 0.0,
            voiced_frames: 0,
            emphasized_word: None,
        }
    }
}

/// Per-user rolling neutral prosody baseline tracker.
///
/// Automatically bootstraps on the user's first normal voiced utterance and slowly EMA-adapts on
/// neutral speech so bass/soprano voices and quiet/hot microphones calibrate effortlessly.
#[derive(Clone, Debug)]
pub struct ProsodyTracker {
    has_rms_baseline: bool,
    has_f0_baseline: bool,
    has_rate_baseline: bool,
    neutral_updates: u64,
    baseline_rms_db: f32,
    baseline_f0_log_hz: f32,
    baseline_f0_iqr_st: f32,
    baseline_syl_rate: f32,
}

impl Default for ProsodyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ProsodyTracker {
    pub fn new() -> Self {
        Self {
            has_rms_baseline: false,
            has_f0_baseline: false,
            has_rate_baseline: false,
            neutral_updates: 0,
            baseline_rms_db: -20.0,
            baseline_f0_log_hz: 160.0_f32.ln(),
            baseline_f0_iqr_st: 1.8,
            baseline_syl_rate: 4.0,
        }
    }

    /// Clear all learned per-user baselines (invoked on voice-profile reset).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn is_initialized(&self) -> bool {
        self.has_rms_baseline
    }

    pub fn baseline_rms_db(&self) -> f32 {
        self.baseline_rms_db
    }

    pub fn baseline_f0_hz(&self) -> f32 {
        self.baseline_f0_log_hz.exp()
    }

    pub fn baseline_syl_rate(&self) -> f32 {
        self.baseline_syl_rate
    }

    /// Analyze a 16 kHz mono utterance + transcript, classify its [`ProsodyStyle`], align any
    /// emphasized content word, and update the per-user neutral baseline when appropriate.
    pub fn analyze(&mut self, audio_16k: &[f32], src_text: &str) -> ProsodyAnalysis {
        let mut raw = extract_raw_features(audio_16k);
        if raw.active_frames == 0 || raw.active_duration_s < 0.15 {
            let trimmed = src_text.trim();
            let style = if trimmed.ends_with('?') || trimmed.ends_with('？') {
                ProsodyStyle::Questioning
            } else {
                ProsodyStyle::Neutral
            };
            return ProsodyAnalysis {
                style,
                ..ProsodyAnalysis::default()
            };
        }

        // Compute deltas relative to user's own neutral baseline (zeroed before bootstrap so
        // the very first neutral utterance is never misclassified due to mic gain or voice pitch).
        let delta_db = if self.has_rms_baseline {
            raw.rms_db - self.baseline_rms_db
        } else {
            0.0
        };
        let median_delta_db = if self.has_rms_baseline {
            raw.median_voiced_db - self.baseline_rms_db
        } else {
            0.0
        };
        let delta_f0_st = if self.has_f0_baseline && raw.median_f0_hz > 0.0 {
            semitones_from_log_diff(raw.median_f0_hz.ln() - self.baseline_f0_log_hz)
        } else {
            0.0
        };
        let rate_ratio = if self.has_rate_baseline && raw.syllable_rate > 0.4 {
            raw.syllable_rate / self.baseline_syl_rate.max(0.5)
        } else {
            1.0
        };

        let trimmed = src_text.trim();
        let has_question_mark = trimmed.ends_with('?') || trimmed.ends_with('？');
        let has_exclamation = trimmed.ends_with('!') || trimmed.ends_with('！');

        let style = classify_prosody(
            &raw,
            delta_db,
            median_delta_db,
            delta_f0_st,
            rate_ratio,
            has_question_mark,
            has_exclamation,
        );

        let emphasized_word = if matches!(style, ProsodyStyle::Emphatic | ProsodyStyle::Excited) {
            align_emphasized_word(src_text, raw.peak_pos_frac)
        } else {
            None
        };

        // Update rolling neutral baseline cleanly without letting expressive utterances drift it.
        self.update_baseline(&raw, style);

        raw.delta_db = delta_db;
        raw.delta_f0_semitones = delta_f0_st;
        raw.rate_ratio = rate_ratio;

        ProsodyAnalysis {
            style,
            rms_db: raw.rms_db,
            median_voiced_db: raw.median_voiced_db,
            p90_voiced_db: raw.p90_voiced_db,
            p95_voiced_db: raw.p95_voiced_db,
            peak_emphasis_db: raw.peak_emphasis_db,
            peak_pos_frac: raw.peak_pos_frac,
            median_f0_hz: raw.median_f0_hz,
            f0_iqr_semitones: raw.f0_iqr_semitones,
            peak_f0_semitones: raw.peak_f0_semitones,
            local_peak_f0_semitones: raw.local_peak_f0_semitones,
            tail_slope_semitones: raw.tail_slope_semitones,
            syllable_rate: raw.syllable_rate,
            delta_db,
            delta_f0_semitones: delta_f0_st,
            rate_ratio,
            active_duration_s: raw.active_duration_s,
            voiced_frames: raw.voiced_frames,
            emphasized_word,
        }
    }

    fn update_baseline(&mut self, raw: &RawAcousticFeatures, style: ProsodyStyle) {
        if raw.active_duration_s < 0.25 {
            return;
        }
        // Bootstrap on first normal/moderate utterance (using median_voiced_db so even a
        // single stressed word on utterance #1 doesn't bias the baseline upward).
        if !self.has_rms_baseline {
            if matches!(
                style,
                ProsodyStyle::Neutral | ProsodyStyle::Emphatic | ProsodyStyle::Questioning
            ) {
                self.baseline_rms_db = raw.median_voiced_db;
                self.has_rms_baseline = true;
            }
        }
        if !self.has_f0_baseline && raw.voiced_frames >= 5 && raw.median_f0_hz > 0.0 {
            if matches!(
                style,
                ProsodyStyle::Neutral | ProsodyStyle::Emphatic | ProsodyStyle::Questioning
            ) {
                self.baseline_f0_log_hz = raw.median_f0_hz.ln();
                self.baseline_f0_iqr_st = raw.f0_iqr_semitones.clamp(0.6, 3.5);
                self.has_f0_baseline = true;
            }
        }
        if !self.has_rate_baseline && raw.active_duration_s >= 0.45 && raw.syllable_rate >= 1.2 {
            if matches!(
                style,
                ProsodyStyle::Neutral | ProsodyStyle::Emphatic | ProsodyStyle::Questioning
            ) {
                self.baseline_syl_rate = raw.syllable_rate.clamp(1.5, 7.5);
                self.has_rate_baseline = true;
            }
        }

        // Steady slow EMA update ONLY on neutral (and very gently on median of emphatic).
        let alpha = match style {
            ProsodyStyle::Neutral => {
                self.neutral_updates += 1;
                if self.neutral_updates <= 3 {
                    0.22
                } else {
                    0.12
                }
            }
            ProsodyStyle::Emphatic => 0.04,
            _ => 0.0,
        };
        if alpha <= 0.0 {
            return;
        }
        if self.has_rms_baseline {
            let target_db = if style == ProsodyStyle::Neutral {
                raw.rms_db
            } else {
                raw.median_voiced_db
            };
            self.baseline_rms_db = ema(self.baseline_rms_db, target_db, alpha);
        }
        if self.has_f0_baseline && raw.voiced_frames >= 5 && raw.median_f0_hz > 0.0 {
            self.baseline_f0_log_hz = ema(self.baseline_f0_log_hz, raw.median_f0_hz.ln(), alpha);
            if style == ProsodyStyle::Neutral {
                self.baseline_f0_iqr_st = ema(
                    self.baseline_f0_iqr_st,
                    raw.f0_iqr_semitones.clamp(0.4, 3.5),
                    alpha,
                );
            }
        }
        if self.has_rate_baseline
            && style == ProsodyStyle::Neutral
            && raw.active_duration_s >= 0.45
            && raw.syllable_rate >= 1.2
        {
            self.baseline_syl_rate = ema(
                self.baseline_syl_rate,
                raw.syllable_rate.clamp(1.5, 7.5),
                alpha,
            );
        }
    }
}

/// Map normalized peak-stress position (`0.0..=1.0`) onto the most likely content word in
/// `src_text`, skipping short stopwords like `"a"`, `"the"`, `"is"`, `"was"`, `"that"`, `"this"`.
pub fn align_emphasized_word(src_text: &str, peak_pos_frac: f32) -> Option<String> {
    let frac = peak_pos_frac.clamp(0.0, 1.0);
    let mut words: Vec<(String, f32, bool)> = Vec::new();
    let mut total_w = 0.0f32;

    for raw_tok in src_text.split_whitespace() {
        let cleaned = trim_word_punct(raw_tok);
        if cleaned.is_empty() {
            continue;
        }
        let char_count = cleaned.chars().count();
        let has_non_ascii_alpha = cleaned.chars().any(|c| !c.is_ascii() && c.is_alphabetic());
        let low = cleaned.to_lowercase();
        let is_content = if has_non_ascii_alpha {
            char_count >= 1
        } else {
            char_count >= 2 && !STRESS_STOPWORDS.contains(&low.as_str())
        };
        let weight = (char_count.max(2) as f32).min(14.0);
        total_w += weight;
        words.push((low, weight, is_content));
    }

    if words.is_empty() || total_w <= 0.0 {
        return None;
    }

    let mut best: Option<(String, f32)> = None;
    let mut cum = 0.0f32;
    for (word, weight, is_content) in words {
        let start = cum / total_w;
        cum += weight;
        let end = cum / total_w;
        if !is_content {
            continue;
        }
        // Distance = 0 if `frac` falls inside the word's span, else distance to nearest edge
        // (with midpoint tie-break).
        let edge_dist = if frac < start {
            start - frac
        } else if frac > end {
            frac - end
        } else {
            0.0
        };
        let center = 0.5 * (start + end);
        let score = edge_dist + 0.05 * (frac - center).abs();
        if best.as_ref().is_none_or(|(_, bs)| score < *bs) {
            best = Some((word, score));
        }
    }

    best.map(|(w, _)| w)
}

/// Apply prosody-driven punctuation cues to the ASR source transcript BEFORE machine translation.
///
/// - `Neutral` (and `Gentle` / `Urgent` / `Deliberate`): returned **100% untouched** (never invents
///   artificial `!` or `?`).
/// - `Emphatic` / `Excited`: promotes trailing `.` (or bare word) to `!` (or `！` for CJK) so
///   HY-MT1.5 naturally picks expressive target-language phrasing.
/// - `Questioning`: promotes trailing `.` (or bare word) to `?` (or `？` for CJK) when rising
///   intonation was detected even if ASR omitted `?`.
pub fn apply_prosody_to_source_text(src_text: &str, analysis: &ProsodyAnalysis) -> String {
    let trimmed = src_text.trim();
    if trimmed.is_empty() {
        return src_text.to_string();
    }
    let use_fullwidth = has_cjk_or_kana(trimmed);

    match analysis.style {
        ProsodyStyle::Neutral
        | ProsodyStyle::Gentle
        | ProsodyStyle::Urgent
        | ProsodyStyle::Deliberate => src_text.to_string(),
        ProsodyStyle::Emphatic | ProsodyStyle::Excited => {
            if trimmed.ends_with('!')
                || trimmed.ends_with('！')
                || trimmed.ends_with('?')
                || trimmed.ends_with('？')
                || trimmed.ends_with("...")
                || trimmed.ends_with('…')
            {
                return src_text.to_string();
            }
            let mark = if use_fullwidth { '！' } else { '!' };
            if let Some(stem) = trimmed.strip_suffix('.').or_else(|| trimmed.strip_suffix('。')) {
                format!("{stem}{mark}")
            } else {
                format!("{trimmed}{mark}")
            }
        }
        ProsodyStyle::Questioning => {
            if trimmed.ends_with('?')
                || trimmed.ends_with('？')
                || trimmed.ends_with('!')
                || trimmed.ends_with('！')
                || trimmed.ends_with("...")
                || trimmed.ends_with('…')
            {
                return src_text.to_string();
            }
            let mark = if use_fullwidth { '？' } else { '?' };
            if let Some(stem) = trimmed.strip_suffix('.').or_else(|| trimmed.strip_suffix('。')) {
                format!("{stem}{mark}")
            } else {
                format!("{trimmed}{mark}")
            }
        }
    }
}

/// Format target text with VoxCPM2's native Controllable Voice Cloning parenthesized style prefix
/// (e.g. `"(emphatic, expressive tone)それは最高だった！"`).
///
/// For `ProsodyStyle::Neutral`, returns trimmed `text` unchanged so VoxCPM2 clones the speaker's
/// natural neutral voice faithfully.
pub fn format_voxcpm_styled_text(style: ProsodyStyle, text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    match style.voxcpm_tag() {
        Some(tag) => format!("{tag}{trimmed}"),
        None => trimmed.to_string(),
    }
}

/// Apply bounded musical gain (`style.output_gain()`) with a smooth C1 `tanh` safety ceiling at
/// `0.96` (zero hard clipping!) and an optional 8 ms fade-in on the first 48 kHz streaming chunk.
pub fn apply_prosody_gain_and_polish(wav: &[f32], gain: f32, is_first: bool, sample_rate: usize) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    let g = gain.clamp(0.5, 1.35);
    let mut out: Vec<f32> = wav
        .iter()
        .map(|&s| {
            let scaled = s * g;
            let a = scaled.abs();
            if a > 0.88 {
                // Smooth C1 soft knee starting at 0.88, asymptotically capped strictly at 0.96
                scaled.signum() * (0.88 + 0.08 * ((a - 0.88) * 12.5).tanh())
            } else {
                scaled
            }
        })
        .collect();

    if is_first {
        let fade = ((sample_rate * 8) / 1000).min(out.len());
        if fade > 1 {
            let denom = (fade - 1) as f32;
            for (i, v) in out.iter_mut().take(fade).enumerate() {
                *v *= i as f32 / denom;
            }
        }
    }
    out
}

/// Stateless acoustic summary helper (useful for verifying generated TTS audio prosody metrics!).
pub fn analyze_clip_metrics_16k(audio_16k: &[f32]) -> ProsodyAnalysis {
    let mut tracker = ProsodyTracker::new();
    tracker.analyze(audio_16k, "")
}

// ---------------------------------------------------------------------------
// Internal DSP & Feature Extraction (Zero Allocations in Hot Loops)

#[derive(Default)]
struct RawAcousticFeatures {
    active_frames: usize,
    voiced_frames: usize,
    active_duration_s: f32,
    rms_db: f32,
    median_voiced_db: f32,
    p90_voiced_db: f32,
    p95_voiced_db: f32,
    peak_emphasis_db: f32,
    peak_pos_frac: f32,
    median_f0_hz: f32,
    f0_iqr_semitones: f32,
    peak_f0_semitones: f32,
    local_peak_f0_semitones: f32,
    tail_slope_semitones: f32,
    tail_db_delta: f32,
    syllable_rate: f32,
    delta_db: f32,
    delta_f0_semitones: f32,
    rate_ratio: f32,
}

fn extract_raw_features(audio_16k: &[f32]) -> RawAcousticFeatures {
    if audio_16k.len() < PROSODY_WIN_SAMPLES {
        return RawAcousticFeatures::default();
    }

    let n_frames = 1 + (audio_16k.len() - PROSODY_WIN_SAMPLES) / PROSODY_HOP_SAMPLES;
    let mut frame_rms = Vec::with_capacity(n_frames);
    let mut frame_db = Vec::with_capacity(n_frames);

    // Per-frame DC-removed RMS (prevents silent tails from picking up nonzero bias if speech has DC offset).
    for f in 0..n_frames {
        let start = f * PROSODY_HOP_SAMPLES;
        let win = &audio_16k[start..start + PROSODY_WIN_SAMPLES];
        let win_mean =
            (win.iter().map(|&s| s as f64).sum::<f64>() / PROSODY_WIN_SAMPLES as f64) as f32;
        let mut sum_sq = 0.0f64;
        for &s in win {
            let v = (s - win_mean) as f64;
            sum_sq += v * v;
        }
        let rms = (sum_sq / PROSODY_WIN_SAMPLES as f64).sqrt() as f32;
        frame_rms.push(rms);
        frame_db.push(rms_to_db(rms));
    }

    // Robust peak reference (p98) so a single mic click doesn't push active speech below floor.
    let mut sorted_all_db = frame_db.clone();
    sorted_all_db.sort_by(|a, b| a.total_cmp(b));
    let ref_max_db = percentile_sorted(&sorted_all_db, 0.98);
    if ref_max_db <= -52.0 {
        return RawAcousticFeatures::default();
    }

    let active_thresh_db = (ref_max_db - 26.0).max(-52.0);
    let mut is_active = vec![false; n_frames];
    let mut first_active = n_frames;
    let mut last_active = 0usize;
    let mut active_indices = Vec::with_capacity(n_frames);

    for (i, &db) in frame_db.iter().enumerate() {
        if db >= active_thresh_db {
            is_active[i] = true;
            if first_active == n_frames {
                first_active = i;
            }
            last_active = i;
            active_indices.push(i);
        }
    }

    if active_indices.is_empty() {
        return RawAcousticFeatures::default();
    }

    // Overall active RMS in dBFS.
    let mean_active_sq: f64 = active_indices
        .iter()
        .map(|&i| {
            let r = frame_rms[i] as f64;
            r * r
        })
        .sum::<f64>()
        / active_indices.len() as f64;
    let rms_db = rms_to_db(mean_active_sq.sqrt() as f32);

    // Run pure-Rust YIN pitch tracker (75..=420 Hz) only on active frames (with local DC removal).
    let mut frame_f0: Vec<Option<f32>> = vec![None; n_frames];
    let mut yin_diff = [0.0f32; YIN_MAX_TAU + 1];
    let mut yin_buf = [0.0f32; YIN_INTEG_WIN + YIN_MAX_TAU];
    for &i in &active_indices {
        let start = i * PROSODY_HOP_SAMPLES;
        let avail = audio_16k.len() - start;
        if avail >= YIN_MAX_TAU + 80 {
            let integ = YIN_INTEG_WIN.min(avail - YIN_MAX_TAU);
            let len = integ + YIN_MAX_TAU;
            let slice = &audio_16k[start..start + len];
            let m = (slice.iter().map(|&v| v as f64).sum::<f64>() / len as f64) as f32;
            for (dst, &src) in yin_buf[..len].iter_mut().zip(slice.iter()) {
                *dst = src - m;
            }
            frame_f0[i] = estimate_yin_f0(&yin_buf[..len], integ, &mut yin_diff);
        }
    }

    // 3-point median filter over voiced F0 frames to eliminate isolated single-frame octave glitches.
    let raw_f0 = frame_f0.clone();
    for i in 1..n_frames.saturating_sub(1) {
        if let (Some(a), Some(b), Some(c)) = (raw_f0[i - 1], raw_f0[i], raw_f0[i + 1]) {
            let mut tri = [a, b, c];
            tri.sort_by(|x, y| x.total_cmp(y));
            frame_f0[i] = Some(tri[1]);
        }
    }

    let mut voiced_indices = Vec::with_capacity(active_indices.len());
    let mut voiced_f0s = Vec::with_capacity(active_indices.len());
    for &i in &active_indices {
        if let Some(f0) = frame_f0[i] {
            voiced_indices.push(i);
            voiced_f0s.push(f0);
        }
    }

    // Energy distribution across voiced frames (falling back to active frames if speech is whispered).
    let energy_src = if voiced_indices.len() >= 4 {
        &voiced_indices
    } else {
        &active_indices
    };
    let mut sorted_voiced_db: Vec<f32> = energy_src.iter().map(|&i| frame_db[i]).collect();
    sorted_voiced_db.sort_by(|a, b| a.total_cmp(b));

    let median_voiced_db = percentile_sorted(&sorted_voiced_db, 0.50);
    let p90_voiced_db = percentile_sorted(&sorted_voiced_db, 0.90);
    let p95_voiced_db = percentile_sorted(&sorted_voiced_db, 0.95);
    let peak_emphasis_db = (p95_voiced_db - median_voiced_db).max(0.0);

    // F0 summary statistics in Hz and semitones.
    let (median_f0_hz, f0_iqr_semitones, peak_f0_semitones) = if !voiced_f0s.is_empty() {
        let mut sorted_f0 = voiced_f0s.clone();
        sorted_f0.sort_by(|a, b| a.total_cmp(b));
        let med = percentile_sorted(&sorted_f0, 0.50);
        let p25 = percentile_sorted(&sorted_f0, 0.25);
        let p75 = percentile_sorted(&sorted_f0, 0.75);
        let p95 = percentile_sorted(&sorted_f0, 0.95);
        let iqr_st = semitones_ratio(p75, p25).max(0.0);
        let pk_st = semitones_ratio(p95, med).max(0.0);
        (med, iqr_st, pk_st)
    } else {
        (0.0, 0.0, 0.0)
    };

    // Smooth energy contour (5-frame Hann kernel = 50 ms) for stress peak localization & syllables.
    let mut smooth_db = vec![-120.0f32; n_frames];
    for i in 0..n_frames {
        let w_sum = |off: isize| -> f32 {
            let idx = (i as isize + off).clamp(0, (n_frames - 1) as isize) as usize;
            frame_db[idx]
        };
        smooth_db[i] = 0.1 * w_sum(-2)
            + 0.2 * w_sum(-1)
            + 0.4 * w_sum(0)
            + 0.2 * w_sum(1)
            + 0.1 * w_sum(2);
    }

    // Locate combined peak energy + F0 prominence frame within [first_active..=last_active].
    let span = (last_active - first_active).max(1);
    let mut best_i = first_active;
    let mut best_score = f32::NEG_INFINITY;
    for &i in &active_indices {
        let e_prom = smooth_db[i] - median_voiced_db;
        let f0_prom = match frame_f0[i] {
            Some(f0) if median_f0_hz > 0.0 => semitones_ratio(f0, median_f0_hz).clamp(-2.0, 8.0),
            _ => 0.0,
        };
        let score = e_prom + 0.65 * f0_prom;
        if score > best_score {
            best_score = score;
            best_i = i;
        }
    }
    let peak_pos_frac = ((best_i - first_active) as f32 / span as f32).clamp(0.0, 1.0);

    // Local F0 jump (semitones above utterance median) within ±50 ms of the stress peak.
    let local_peak_f0_semitones = if median_f0_hz > 0.0 {
        let lo = best_i.saturating_sub(5);
        let hi = (best_i + 5).min(n_frames - 1);
        let mut local_max_st = 0.0f32;
        for f0 in frame_f0[lo..=hi].iter().flatten() {
            local_max_st = local_max_st.max(semitones_ratio(*f0, median_f0_hz));
        }
        local_max_st
    } else {
        0.0
    };

    // Tail slope: compare last 25% of active span vs preceding 50% (25%..75%) for rising questions.
    let mid_start = first_active + (span / 4);
    let tail_start = first_active + ((span * 3) / 4);
    let mut mid_f0 = Vec::new();
    let mut tail_f0 = Vec::new();
    let mut mid_dbs = Vec::new();
    let mut tail_dbs = Vec::new();
    for &i in &active_indices {
        if i >= mid_start && i < tail_start {
            mid_dbs.push(frame_db[i]);
            if let Some(f0) = frame_f0[i] {
                mid_f0.push(f0);
            }
        } else if i >= tail_start {
            tail_dbs.push(frame_db[i]);
            if let Some(f0) = frame_f0[i] {
                tail_f0.push(f0);
            }
        }
    }
    let tail_slope_semitones = if mid_f0.len() >= 3 && tail_f0.len() >= 2 {
        mid_f0.sort_by(|a, b| a.total_cmp(b));
        tail_f0.sort_by(|a, b| a.total_cmp(b));
        let mid_med = percentile_sorted(&mid_f0, 0.50);
        let tail_med = percentile_sorted(&tail_f0, 0.50);
        semitones_ratio(tail_med, mid_med)
    } else if voiced_f0s.len() >= 6 {
        // Fallback for short utterances with sparse voicing: split voiced frames into 25%..75% vs last 25%
        let n = voiced_f0s.len();
        let a = n / 4;
        let b = (n * 3) / 4;
        let mut mf = voiced_f0s[a..b].to_vec();
        let mut tf = voiced_f0s[b..].to_vec();
        mf.sort_by(|x, y| x.total_cmp(y));
        tf.sort_by(|x, y| x.total_cmp(y));
        semitones_ratio(percentile_sorted(&tf, 0.50), percentile_sorted(&mf, 0.50))
    } else {
        0.0
    };
    let tail_db_delta = if !mid_dbs.is_empty() && !tail_dbs.is_empty() {
        mid_dbs.sort_by(|a, b| a.total_cmp(b));
        tail_dbs.sort_by(|a, b| a.total_cmp(b));
        percentile_sorted(&tail_dbs, 0.75) - percentile_sorted(&mid_dbs, 0.75)
    } else {
        0.0
    };

    // Speaking pace: count prominent voiced syllable-nucleus peaks in smoothed energy envelope.
    let active_duration_s = ((last_active - first_active + 1) as f32) * 0.010;
    let syllable_rate = estimate_syllable_rate(
        &smooth_db[first_active..=last_active],
        median_voiced_db,
        active_duration_s,
    );

    RawAcousticFeatures {
        active_frames: active_indices.len(),
        voiced_frames: voiced_indices.len(),
        active_duration_s,
        rms_db,
        median_voiced_db,
        p90_voiced_db,
        p95_voiced_db,
        peak_emphasis_db,
        peak_pos_frac,
        median_f0_hz,
        f0_iqr_semitones,
        peak_f0_semitones,
        local_peak_f0_semitones,
        tail_slope_semitones,
        tail_db_delta,
        syllable_rate,
        delta_db: 0.0,
        delta_f0_semitones: 0.0,
        rate_ratio: 1.0,
    }
}

fn classify_prosody(
    raw: &RawAcousticFeatures,
    delta_db: f32,
    median_delta_db: f32,
    delta_f0_st: f32,
    rate_ratio: f32,
    has_question_mark: bool,
    has_exclamation: bool,
) -> ProsodyStyle {
    // 1. Explicit question punctuation (unless shouting with extreme excited intensity)
    if has_question_mark && !(delta_db >= 4.5 && delta_f0_st >= 3.0) {
        return ProsodyStyle::Questioning;
    }

    // 2. Urgent: elevated loudness + faster cadence (without wide joyful excited pitch swing)
    if delta_db >= 2.5 && rate_ratio >= 1.25 && raw.f0_iqr_semitones < 3.0 {
        return ProsodyStyle::Urgent;
    }

    // 3. Excited: WHOLE-UTTERANCE elevated loudness + elevated pitch (+ expressive F0 spread or `!`).
    //    Checking `delta_f0_st >= 2.0` (or sustained `median_delta_db >= 3.0`) ensures a normal-baseline
    //    sentence with one strongly stressed word ("That was AWESOME.") classifies as `Emphatic`, not `Excited`!
    if (delta_db >= 3.0
        && delta_f0_st >= 2.0
        && (raw.f0_iqr_semitones >= 2.4 || has_exclamation || raw.peak_f0_semitones >= 3.0))
        || (median_delta_db >= 3.0 && delta_f0_st >= 1.8 && raw.f0_iqr_semitones >= 2.8)
        || (has_exclamation && median_delta_db >= 2.2 && delta_f0_st >= 1.5)
    {
        return ProsodyStyle::Excited;
    }

    // 4. Urgent fallback when loud + fast even with expressive pitch
    if delta_db >= 2.5 && rate_ratio >= 1.25 {
        return ProsodyStyle::Urgent;
    }

    // 5. Emphatic: strong local word stress (loud peak burst >= 5.0 dB, OR sharp local F0 accent
    //    paired with elevated loudness — excluding flat-loudness rising question tails!).
    let is_flat_rising_question = raw.tail_slope_semitones >= 2.2 && raw.tail_db_delta < 3.0;
    let strong_word_stress = raw.peak_emphasis_db >= 5.0
        || (!is_flat_rising_question
            && raw.local_peak_f0_semitones >= 3.0
            && raw.peak_emphasis_db >= 3.8)
        || (has_exclamation && raw.peak_emphasis_db >= 3.8);
    if strong_word_stress {
        return ProsodyStyle::Emphatic;
    }

    // 6. Rising-pitch Questioning (even if ASR omitted `?`, and not final-word loud stress)
    if raw.tail_slope_semitones >= 2.2 && raw.tail_db_delta < 4.0 {
        return ProsodyStyle::Questioning;
    }

    // 7. Gentle: noticeably softer than baseline with calm, narrow pitch variation
    if delta_db <= -3.5 && raw.f0_iqr_semitones <= 2.6 {
        return ProsodyStyle::Gentle;
    }

    // 8. Deliberate: slower cadence with steady/low pitch
    if rate_ratio <= 0.78 && delta_f0_st <= 1.2 && raw.f0_iqr_semitones <= 2.8 {
        return ProsodyStyle::Deliberate;
    }

    // 9. Strictly Neutral!
    ProsodyStyle::Neutral
}

/// Pure-Rust YIN pitch estimator (de Cheveigné & Kawahara, 2002) with CMNDF + parabolic refinement.
fn estimate_yin_f0(frame: &[f32], integ_win: usize, diff: &mut [f32; YIN_MAX_TAU + 1]) -> Option<f32> {
    if integ_win < 64 || frame.len() < integ_win + YIN_MAX_TAU {
        return None;
    }

    diff[0] = 0.0;
    let mut running_sum = 0.0f32;
    let mut cmndf = [1.0f32; YIN_MAX_TAU + 1];
    cmndf[0] = 1.0;

    for tau in 1..=YIN_MAX_TAU {
        let mut acc = 0.0f32;
        let a = &frame[..integ_win];
        let b = &frame[tau..tau + integ_win];
        for j in 0..integ_win {
            let d = a[j] - b[j];
            acc += d * d;
        }
        diff[tau] = acc;
        running_sum += acc;
        cmndf[tau] = if running_sum > 1e-12 {
            acc * (tau as f32) / running_sum
        } else {
            1.0
        };
    }

    // Step 4: Find first local minimum below strict voicing threshold (0.18), else best global
    // minimum below relaxed breathy-speech threshold (0.28).
    let mut chosen_tau: Option<usize> = None;
    let mut tau = YIN_MIN_TAU;
    while tau <= YIN_MAX_TAU {
        if cmndf[tau] < 0.18 {
            while tau + 1 <= YIN_MAX_TAU && cmndf[tau + 1] < cmndf[tau] {
                tau += 1;
            }
            chosen_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    if chosen_tau.is_none() {
        let mut best_t = YIN_MIN_TAU;
        let mut best_v = cmndf[YIN_MIN_TAU];
        for (t, &v) in cmndf
            .iter()
            .enumerate()
            .take(YIN_MAX_TAU + 1)
            .skip(YIN_MIN_TAU + 1)
        {
            if v < best_v {
                best_v = v;
                best_t = t;
            }
        }
        if best_v < 0.28 {
            chosen_tau = Some(best_t);
        }
    }

    let t = chosen_tau?;
    // Step 5: Parabolic interpolation around `t` for sub-sample F0 accuracy.
    let refined_tau = if t > YIN_MIN_TAU && t < YIN_MAX_TAU {
        let s0 = cmndf[t - 1];
        let s1 = cmndf[t];
        let s2 = cmndf[t + 1];
        let denom = 2.0 * (s0 - 2.0 * s1 + s2);
        if denom.abs() > 1e-8 {
            let shift = ((s0 - s2) / denom).clamp(-0.5, 0.5);
            t as f32 + shift
        } else {
            t as f32
        }
    } else {
        t as f32
    };

    if refined_tau <= 0.0 {
        return None;
    }
    let f0 = (ASR_RATE as f32) / refined_tau;
    if (YIN_MIN_F0_HZ..=YIN_MAX_F0_HZ).contains(&f0) {
        Some(f0)
    } else {
        None
    }
}

/// Count voiced syllable-nucleus peaks in a 10 ms-hop smoothed dB energy contour.
fn estimate_syllable_rate(smooth_db: &[f32], median_voiced_db: f32, active_duration_s: f32) -> f32 {
    if smooth_db.len() < 5 || active_duration_s < 0.25 {
        return 0.0;
    }
    let min_peak_db = median_voiced_db - 10.0;
    let min_prominence_db = 2.5f32;
    let min_spacing_frames = 9usize; // 90 ms minimum between syllable nuclei

    let mut peaks = 0usize;
    let mut last_peak_idx: Option<usize> = None;
    let mut min_since_last = smooth_db[0];

    for i in 1..smooth_db.len() - 1 {
        let cur = smooth_db[i];
        if cur < min_since_last {
            min_since_last = cur;
        }
        let is_local_max = cur >= smooth_db[i - 1] && cur > smooth_db[i + 1];
        if is_local_max && cur >= min_peak_db {
            let spaced = last_peak_idx.is_none_or(|p| i - p >= min_spacing_frames);
            let prominent =
                (last_peak_idx.is_none() && cur >= min_peak_db + 2.0) || (cur - min_since_last >= min_prominence_db);
            if spaced && prominent {
                peaks += 1;
                last_peak_idx = Some(i);
                min_since_last = cur;
            }
        }
    }

    (peaks.max(1) as f32) / active_duration_s
}

#[inline]
fn rms_to_db(rms: f32) -> f32 {
    20.0 * rms.max(1e-6).log10()
}

#[inline]
fn semitones_from_log_diff(log_diff: f32) -> f32 {
    12.0 * log_diff / std::f32::consts::LN_2
}

#[inline]
fn semitones_ratio(f_hz: f32, f_ref_hz: f32) -> f32 {
    if f_hz <= 0.0 || f_ref_hz <= 0.0 {
        return 0.0;
    }
    12.0 * (f_hz / f_ref_hz).log2()
}

#[inline]
fn ema(cur: f32, sample: f32, alpha: f32) -> f32 {
    cur * (1.0 - alpha) + sample * alpha
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn trim_word_punct(tok: &str) -> &str {
    tok.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | '\''
                | '"'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '…'
                | '—'
                | '-'
                | '。'
                | '、'
                | '！'
                | '？'
                | '「'
                | '」'
                | '『'
                | '』'
                | '“'
                | '”'
                | '‘'
                | '’'
        )
    })
}

fn has_cjk_or_kana(text: &str) -> bool {
    text.chars().any(|c| {
        let o = c as u32;
        (0x3040..=0x30FF).contains(&o) || (0x4E00..=0x9FFF).contains(&o)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    /// Synthesize a realistic harmonic speech-like signal with configurable per-syllable amplitude
    /// envelope and time-varying F0 contour.
    fn synth_syllable_speech(
        duration_s: f32,
        syl_rate_hz: f32,
        base_amp: f32,
        f0_fn: impl Fn(f32) -> f32,
        amp_scale_fn: impl Fn(f32) -> f32,
    ) -> Vec<f32> {
        let n = (duration_s * ASR_RATE as f32).round() as usize;
        let mut out = Vec::with_capacity(n);
        let mut phase = 0.0f64;
        for i in 0..n {
            let t = i as f32 / ASR_RATE as f32;
            let frac = t / duration_s.max(1e-4);
            let f0 = f0_fn(frac).clamp(75.0, 420.0);
            phase += (TAU as f64) * (f0 as f64) / (ASR_RATE as f64);
            // Smooth syllable-nucleus modulation (dips ~12 dB between syllables so nuclei are distinct)
            let syl_env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * syl_rate_hz * t).cos()).powf(1.2);
            let amp = base_amp * syl_env * amp_scale_fn(frac);
            let harmonic =
                0.65 * (phase.sin() as f32) + 0.25 * ((2.0 * phase).sin() as f32) + 0.10 * ((3.0 * phase).sin() as f32);
            out.push((amp * harmonic).clamp(-0.98, 0.98));
        }
        out
    }

    fn prime_neutral_baseline(tracker: &mut ProsodyTracker) {
        // Feed 3 neutral utterances (~150 Hz, 4.0 syl/s, amp=0.14) to settle per-user baseline
        for _ in 0..3 {
            let neutral = synth_syllable_speech(
                1.5,
                4.0,
                0.14,
                |frac| 150.0 + 4.0 * (TAU * frac).sin(),
                |_| 1.0,
            );
            let res = tracker.analyze(&neutral, "That was awesome.");
            assert_eq!(res.style, ProsodyStyle::Neutral);
        }
    }

    #[test]
    fn yin_tracks_fundamental_pitch_accurately_across_voices() {
        let mut diff = [0.0f32; YIN_MAX_TAU + 1];
        for &target_f0 in &[95.0f32, 140.0, 210.0, 310.0] {
            let frame: Vec<f32> = (0..(YIN_INTEG_WIN + YIN_MAX_TAU))
                .map(|i| {
                    let t = i as f32 / ASR_RATE as f32;
                    0.6 * (TAU * target_f0 * t).sin()
                        + 0.3 * (TAU * 2.0 * target_f0 * t).sin()
                        + 0.1 * (TAU * 3.0 * target_f0 * t).sin()
                })
                .collect();
            let est = estimate_yin_f0(&frame, YIN_INTEG_WIN, &mut diff)
                .expect("YIN must estimate voiced harmonic pitch");
            assert!(
                (est - target_f0).abs() < 1.5,
                "YIN pitch error too high: target={target_f0} Hz, got={est:.2} Hz"
            );
        }
    }

    #[test]
    fn tracker_distinguishes_all_seven_prosody_styles_accurately() {
        let mut tracker = ProsodyTracker::new();
        prime_neutral_baseline(&mut tracker);
        assert!(tracker.is_initialized());
        assert!((tracker.baseline_f0_hz() - 150.0).abs() < 6.0);

        // 1. Neutral: steady energy, steady pitch, steady pace -> strictly Neutral!
        let neutral_wav = synth_syllable_speech(
            1.4,
            4.0,
            0.14,
            |frac| 150.0 + 3.0 * (TAU * frac).sin(),
            |_| 1.0,
        );
        let neutral_res = tracker.analyze(&neutral_wav, "That was awesome.");
        assert_eq!(neutral_res.style, ProsodyStyle::Neutral);
        assert!(neutral_res.emphasized_word.is_none());
        assert_eq!(
            apply_prosody_to_source_text("That was awesome.", &neutral_res),
            "That was awesome.",
            "Neutral must NEVER add artificial !"
        );
        assert_eq!(
            format_voxcpm_styled_text(neutral_res.style, "それは素晴らしかったです。"),
            "それは素晴らしかったです。"
        );

        // 2. Emphatic (word-stress): normal "That was" + loud (+9 dB) pitch-accented "AWESOME" at the end!
        let emphatic_wav = synth_syllable_speech(
            1.4,
            3.5,
            0.12,
            |frac| if frac > 0.68 { 188.0 } else { 150.0 },
            |frac| if frac > 0.68 { 2.8 } else { 1.0 },
        );
        let emphatic_res = tracker.analyze(&emphatic_wav, "That was awesome.");
        assert_eq!(
            emphatic_res.style,
            ProsodyStyle::Emphatic,
            "word stress burst must classify as Emphatic, got {emphatic_res:?}"
        );
        assert!(emphatic_res.peak_emphasis_db >= 5.0);
        assert!(emphatic_res.peak_pos_frac >= 0.65);
        assert_eq!(emphatic_res.emphasized_word.as_deref(), Some("awesome"));
        assert_eq!(
            apply_prosody_to_source_text("That was awesome.", &emphatic_res),
            "That was awesome!"
        );
        assert_eq!(
            format_voxcpm_styled_text(emphatic_res.style, "それ最高だった！"),
            "それ最高だった！"
        );

        // 3. Excited: loud overall (+5 dB), elevated F0 (+4 st), wide expressive pitch swing!
        let excited_wav = synth_syllable_speech(
            1.5,
            4.3,
            0.26,
            |frac| 195.0 + 38.0 * (2.0 * TAU * frac).sin(),
            |_| 1.0,
        );
        let excited_res = tracker.analyze(&excited_wav, "That was awesome.");
        assert_eq!(
            excited_res.style,
            ProsodyStyle::Excited,
            "loud + high expressive pitch must classify as Excited, got {excited_res:?}"
        );
        assert_eq!(
            apply_prosody_to_source_text("That was awesome.", &excited_res),
            "That was awesome!"
        );

        // 4. Gentle / Soft: noticeably softer (-6 dB) + calm narrow pitch!
        let gentle_wav = synth_syllable_speech(
            1.5,
            3.6,
            0.065,
            |frac| 146.0 + 2.0 * (TAU * frac).sin(),
            |_| 1.0,
        );
        let gentle_res = tracker.analyze(&gentle_wav, "It is okay, take your time.");
        assert_eq!(
            gentle_res.style,
            ProsodyStyle::Gentle,
            "soft calm voice must classify as Gentle, got {gentle_res:?}"
        );
        assert_eq!(gentle_res.style.ui_label(), "Soft");
        assert_eq!(
            apply_prosody_to_source_text("It is okay, take your time.", &gentle_res),
            "It is okay, take your time."
        );

        // 5. Urgent: loud (+4.5 dB) + fast speaking pace (~6.4 syl/s vs 4.0 baseline = 1.6x)!
        let urgent_wav = synth_syllable_speech(
            1.5,
            6.4,
            0.24,
            |frac| 162.0 + 6.0 * (TAU * frac).sin(),
            |_| 1.0,
        );
        let urgent_res = tracker.analyze(&urgent_wav, "Watch out right behind you.");
        assert_eq!(
            urgent_res.style,
            ProsodyStyle::Urgent,
            "loud + fast cadence must classify as Urgent, got {urgent_res:?}"
        );

        // 6. Deliberate: slow cadence (~2.2 syl/s vs 4.0 baseline = 0.55x) + steady low pitch!
        let deliberate_wav = synth_syllable_speech(
            2.0,
            2.2,
            0.14,
            |frac| 145.0 + 2.5 * (TAU * frac).sin(),
            |_| 1.0,
        );
        let deliberate_res = tracker.analyze(&deliberate_wav, "Listen very carefully to this.");
        assert_eq!(
            deliberate_res.style,
            ProsodyStyle::Deliberate,
            "slow steady delivery must classify as Deliberate, got {deliberate_res:?}"
        );

        // 7. Questioning: normal loudness, rising pitch (+4.5 st) in the last 25%!
        let question_wav = synth_syllable_speech(
            1.4,
            4.0,
            0.14,
            |frac| if frac > 0.72 { 150.0 + 48.0 * ((frac - 0.72) / 0.28) } else { 150.0 },
            |_| 1.0,
        );
        let question_res = tracker.analyze(&question_wav, "Are you coming with us.");
        assert_eq!(
            question_res.style,
            ProsodyStyle::Questioning,
            "rising tail pitch must classify as Questioning, got {question_res:?}"
        );
        assert_eq!(question_res.style.ui_label(), "Curious");
        assert_eq!(
            apply_prosody_to_source_text("Are you coming with us.", &question_res),
            "Are you coming with us?"
        );

        // Reset clears baseline cleanly
        tracker.reset();
        assert!(!tracker.is_initialized());
    }

    #[test]
    fn align_emphasized_word_maps_peak_fraction_to_content_words() {
        assert_eq!(
            align_emphasized_word("That was AWESOME!", 0.80).as_deref(),
            Some("awesome")
        );
        assert_eq!(
            align_emphasized_word("That was awesome.", 0.75).as_deref(),
            Some("awesome")
        );
        assert_eq!(
            align_emphasized_word("I think that movie was awesome yesterday", 0.38).as_deref(),
            Some("movie")
        );
        assert_eq!(
            align_emphasized_word("I think that movie was awesome yesterday", 0.68).as_deref(),
            Some("awesome")
        );
        assert_eq!(
            align_emphasized_word("I think that movie was awesome yesterday", 0.92).as_deref(),
            Some("yesterday")
        );
        assert_eq!(align_emphasized_word("the is a to", 0.5), None);
    }

    #[test]
    fn prosody_gain_and_soft_ceiling_never_clips_above_0_96() {
        assert_eq!(ProsodyStyle::Excited.output_gain(), 1.0);
        assert_eq!(ProsodyStyle::Gentle.output_gain(), 1.0);
        let hot = vec![0.95f32; 2048];
        let polished = apply_prosody_gain_and_polish(&hot, 1.18, true, 48_000);
        assert_eq!(polished.len(), hot.len());
        assert_eq!(polished[0], 0.0, "first chunk must start cleanly faded from 0.0");
        let max_abs = polished.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            max_abs <= 0.96,
            "soft tanh safety ceiling must hold <= 0.96, got {max_abs}"
        );

        let gentle = apply_prosody_gain_and_polish(&[0.5f32; 256], 0.78, false, 48_000);
        assert!((gentle[0] - 0.39).abs() < 1e-4);
    }
}
