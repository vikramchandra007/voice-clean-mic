//! Pure-Rust CPU ONNX inference for Silero VAD v5 (`silero_vad.onnx`) and WeSpeaker CAM++_LM
//! speaker voiceprints (`voxceleb_CAM++_LM.onnx`) using `tract-onnx` (ZERO Python / ZERO C++ ORT).
//!
//! Includes:
//! - [`SileroVad`]: Streaming 16 kHz (512-sample / 32 ms window + 64-sample context) Silero VAD v5
//!   speech probability detector on pure-Rust `tract-onnx`.
//! - [`KaldiFbank80`]: Pure-Rust 80-bin Kaldi log-fbank extractor matching
//!   `torchaudio.compliance.kaldi.fbank(..., num_mel_bins=80, frame_length=25, frame_shift=10)`
//!   with Povey window, 0.97 pre-emphasis, DC removal, and per-utterance CMVN mean subtraction.
//! - [`CamPlusPlusExtractor`]: Pure-Rust `tract-onnx` runner for `voxceleb_CAM++_LM.onnx` producing
//!   512-dim L2-normalized speaker voiceprints with dynamic utterance length `T`.

use std::f64::consts::PI;
use std::fmt;
use std::path::Path;

use tract_onnx::prelude::*;

pub const SILERO_SAMPLE_RATE: i64 = 16_000;
pub const SILERO_WINDOW_SAMPLES: usize = 512;
pub const SILERO_CONTEXT_SAMPLES: usize = 64;
pub const SILERO_INPUT_LEN: usize = SILERO_CONTEXT_SAMPLES + SILERO_WINDOW_SAMPLES; // 576
pub const SILERO_STATE_LEN: usize = 2 * 1 * 128;

pub const CAMPP_EMBEDDING_DIM: usize = 512;
pub const CAMPP_MIN_SAMPLES: usize = 6_400; // 0.40s at 16 kHz

type RunnablePlan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Debug)]
pub enum VadDiarError {
    Tract(String),
    InvalidInput(String),
}

impl fmt::Display for VadDiarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tract(msg) => write!(f, "tract-onnx error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid audio/tensor input: {msg}"),
        }
    }
}

impl std::error::Error for VadDiarError {}

impl From<TractError> for VadDiarError {
    fn from(err: TractError) -> Self {
        Self::Tract(format!("{err:#}"))
    }
}

// ---------------------------------------------------------------------------
// Silero VAD v5 Pure-Rust Streaming Runner (`assets/silero_vad.onnx`)

/// Pure-Rust streaming Silero VAD v5 engine running on CPU via `tract-onnx`.
pub struct SileroVad {
    plan: RunnablePlan,
    context: [f32; SILERO_CONTEXT_SAMPLES],
    state: Vec<f32>,
}

impl SileroVad {
    /// Load and optimize `silero_vad.onnx` for 16 kHz streaming (`[1, 576]` audio, `[2, 1, 128]` state).
    pub fn from_onnx_path<P: AsRef<Path>>(path: P) -> Result<Self, VadDiarError> {
        let model = tract_onnx::onnx()
            .model_for_path(path.as_ref())?
            .with_input_fact(0, f32::fact([1, SILERO_INPUT_LEN]).into())?
            .with_input_fact(1, f32::fact([2, 1, 128]).into())?
            .with_input_fact(2, InferenceFact::from(tensor0(SILERO_SAMPLE_RATE)))?
            .into_optimized()?
            .into_runnable()?;

        Ok(Self {
            plan: model,
            context: [0.0f32; SILERO_CONTEXT_SAMPLES],
            state: vec![0.0f32; SILERO_STATE_LEN],
        })
    }

    /// Load and optimize `silero_vad.onnx` directly from in-memory bytes (e.g. `include_bytes!`)
    /// so standalone executables work from any working directory with zero external asset files.
    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<Self, VadDiarError> {
        if bytes.is_empty() {
            return Err(VadDiarError::InvalidInput("empty silero_vad.onnx byte slice".into()));
        }
        let mut cursor = std::io::Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut cursor)?
            .with_input_fact(0, f32::fact([1, SILERO_INPUT_LEN]).into())?
            .with_input_fact(1, f32::fact([2, 1, 128]).into())?
            .with_input_fact(2, InferenceFact::from(tensor0(SILERO_SAMPLE_RATE)))?
            .into_optimized()?
            .into_runnable()?;

        Ok(Self {
            plan: model,
            context: [0.0f32; SILERO_CONTEXT_SAMPLES],
            state: vec![0.0f32; SILERO_STATE_LEN],
        })
    }

    /// Reset recurrent hidden state and 64-sample lookback context.
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
    }

    /// Evaluate speech probability in `[0.0, 1.0]` for one 512-sample (32 ms) 16 kHz mono frame.
    pub fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, VadDiarError> {
        if frame_512.len() != SILERO_WINDOW_SAMPLES {
            return Err(VadDiarError::InvalidInput(format!(
                "Silero VAD v5 at 16 kHz requires exactly {SILERO_WINDOW_SAMPLES} samples, got {}",
                frame_512.len()
            )));
        }

        let mut input_buf = Vec::with_capacity(SILERO_INPUT_LEN);
        input_buf.extend_from_slice(&self.context);
        input_buf.extend_from_slice(frame_512);

        let x = Tensor::from_shape(&[1, SILERO_INPUT_LEN], &input_buf)?;
        let st = Tensor::from_shape(&[2, 1, 128], &self.state)?;
        let sr = tensor0(SILERO_SAMPLE_RATE);

        let outputs = self.plan.run(tvec!(x.into(), st.into(), sr.into()))?;
        if outputs.len() < 2 {
            return Err(VadDiarError::Tract(format!(
                "expected 2 outputs from silero_vad.onnx, got {}",
                outputs.len()
            )));
        }

        let prob = outputs[0].to_array_view::<f32>()?.iter().next().copied().unwrap_or(0.0);
        let next_state = outputs[1].to_array_view::<f32>()?;
        if next_state.len() != SILERO_STATE_LEN {
            return Err(VadDiarError::Tract(format!(
                "unexpected stateN length {}, expected {SILERO_STATE_LEN}",
                next_state.len()
            )));
        }
        for (dst, &src) in self.state.iter_mut().zip(next_state.iter()) {
            *dst = src;
        }
        self.context
            .copy_from_slice(&frame_512[SILERO_WINDOW_SAMPLES - SILERO_CONTEXT_SAMPLES..]);

        Ok(prob)
    }

    /// Run streaming VAD across an arbitrary 16 kHz mono PCM slice (right-padding final partial frame).
    pub fn detect_frames(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>, VadDiarError> {
        self.reset();
        let n_frames = (pcm_16k.len() + SILERO_WINDOW_SAMPLES - 1) / SILERO_WINDOW_SAMPLES;
        let mut probs = Vec::with_capacity(n_frames);
        let mut pad_buf = [0.0f32; SILERO_WINDOW_SAMPLES];
        for chunk in pcm_16k.chunks(SILERO_WINDOW_SAMPLES) {
            let p = if chunk.len() == SILERO_WINDOW_SAMPLES {
                self.process_frame_512(chunk)?
            } else {
                pad_buf.fill(0.0);
                pad_buf[..chunk.len()].copy_from_slice(chunk);
                self.process_frame_512(&pad_buf)?
            };
            probs.push(p);
        }
        Ok(probs)
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust 80-bin Kaldi Log-Fbank Extractor (WeSpeaker CAM++_LM Frontend)

/// Pure-Rust 80-bin Kaldi log-fbank matching `torchaudio.compliance.kaldi.fbank` defaults
/// (`sample_rate=16000`, `frame_length=25ms`, `frame_shift=10ms`, `num_mel_bins=80`, Povey window,
/// `preemphasis=0.97`, DC offset removal, per-utterance CMVN mean subtraction).
pub struct KaldiFbank80 {
    frame_len: usize,
    frame_shift: usize,
    fft_size: usize,
    num_freq_bins: usize,
    num_mels: usize,
    povey_window: Vec<f32>,
    mel_filters: Vec<f32>, // [num_mels, num_freq_bins]
}

impl Default for KaldiFbank80 {
    fn default() -> Self {
        Self::new_16k()
    }
}

/// Frame-level active speech mask at Kaldi framing (`400` samples = 25 ms, `160` hop = 10 ms).
///
/// Uses an adaptive + absolute RMS energy gate with ±2-frame boundary overhang and `<= 40 ms`
/// stop-consonant closure bridging so silence/pauses are excluded while soft speech and natural
/// plosive closures stay intact.
fn compute_active_speech_mask_16k(pcm_16k: &[f32], frame_len: usize, frame_shift: usize) -> Vec<bool> {
    if pcm_16k.len() < frame_len {
        return Vec::new();
    }
    let num_frames = (pcm_16k.len() - frame_len) / frame_shift + 1;
    let mut rms = Vec::with_capacity(num_frames);
    for t in 0..num_frames {
        let start = t * frame_shift;
        let frame = &pcm_16k[start..start + frame_len];
        let mut sum_sq = 0.0f64;
        for &x in frame {
            let xf = x as f64;
            sum_sq += xf * xf;
        }
        rms.push((sum_sq / frame_len as f64).sqrt() as f32);
    }

    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = ((sorted.len() - 1) * 95) / 100;
    let peak_rms = sorted[p95_idx];
    if peak_rms < 0.004 {
        return vec![false; num_frames];
    }

    // Scale gate relative to the clip's own p95 speech energy (-22 dB) with a -62 dBFS
    // digital-silence floor (0.0008) so quiet USB/headset mics aren't clipped to harsh ratios
    // while normal-level clips (>= 0.038 p95) and pure background silence (< 0.004 p95) keep
    // identical behavior.
    let thresh = (peak_rms * 0.08).max(0.0008).min(0.015);
    let raw: Vec<bool> = rms.iter().map(|&r| r >= thresh).collect();

    // Dilate active islands by ±2 frames (20 ms) to keep consonant onsets/offsets intact.
    let mut mask = raw.clone();
    for t in 0..num_frames {
        if raw[t] {
            let lo = t.saturating_sub(2);
            let hi = (t + 2).min(num_frames - 1);
            for m in &mut mask[lo..=hi] {
                *m = true;
            }
        }
    }

    // Bridge brief micro-gaps (<= 4 frames = 40 ms) inside words (e.g. stop closures /p/, /t/, /k/).
    let mut i = 0usize;
    while i < num_frames {
        if !mask[i] {
            let gap_start = i;
            while i < num_frames && !mask[i] {
                i += 1;
            }
            let gap_len = i - gap_start;
            if gap_start > 0 && i < num_frames && gap_len <= 4 {
                for m in &mut mask[gap_start..i] {
                    *m = true;
                }
            }
        } else {
            i += 1;
        }
    }

    mask
}

/// Estimate active voiced speech duration (in seconds) of a 16 kHz mono PCM slice using pure-CPU
/// 25 ms / 10 ms RMS energy gating (excluding leading/trailing silence and inter-word pauses).
pub fn active_speech_duration_secs(pcm_16k: &[f32]) -> f32 {
    let mask = compute_active_speech_mask_16k(pcm_16k, 400, 160);
    if mask.is_empty() {
        return 0.0;
    }
    let active_frames = mask.iter().filter(|&&b| b).count();
    active_frames as f32 * 0.01
}

impl KaldiFbank80 {
    pub fn new_16k() -> Self {
        let sr = 16_000.0f64;
        let frame_len = 400usize; // 25 ms
        let frame_shift = 160usize; // 10 ms
        let fft_size = 512usize; // next power of 2 >= 400
        let num_freq_bins = fft_size / 2 + 1; // 257
        let num_mels = 80usize;

        // Kaldi Povey window = hann(N, periodic=False)^0.85
        let povey_window: Vec<f32> = (0..frame_len)
            .map(|n| {
                let h = 0.5 - 0.5 * (2.0 * PI * n as f64 / (frame_len - 1) as f64).cos();
                h.powf(0.85) as f32
            })
            .collect();

        // Kaldi triangular Mel filterbank in Mel space (`1127 * ln(1 + f / 700)`), 20..8000 Hz
        let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let mel_low = mel(20.0);
        let mel_high = mel(sr * 0.5);
        let mel_delta = (mel_high - mel_low) / ((num_mels + 1) as f64);
        let fft_bin_width = sr / fft_size as f64;

        let mut mel_filters = vec![0.0f32; num_mels * num_freq_bins];
        for m in 0..num_mels {
            let left_mel = mel_low + (m as f64) * mel_delta;
            let center_mel = mel_low + ((m + 1) as f64) * mel_delta;
            let right_mel = mel_low + ((m + 2) as f64) * mel_delta;
            let row = &mut mel_filters[m * num_freq_bins..(m + 1) * num_freq_bins];
            for k in 0..num_freq_bins {
                let f_mel = mel(k as f64 * fft_bin_width);
                let up = (f_mel - left_mel) / (center_mel - left_mel);
                let down = (right_mel - f_mel) / (right_mel - center_mel);
                row[k] = up.min(down).max(0.0) as f32;
            }
        }

        Self {
            frame_len,
            frame_shift,
            fft_size,
            num_freq_bins,
            num_mels,
            povey_window,
            mel_filters,
        }
    }

    /// Extract raw (un-centered) `[num_frames, 80]` Kaldi log-fbank features from 16 kHz mono audio.
    fn extract_raw(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize), VadDiarError> {
        if pcm_16k.len() < self.frame_len {
            return Err(VadDiarError::InvalidInput(format!(
                "audio length {} shorter than 1 Kaldi frame ({})",
                pcm_16k.len(),
                self.frame_len
            )));
        }

        // Peak-normalize to 0.7 and scale to int16 range (exact match to worker.py CAM++ frontend)
        let pk = pcm_16k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if pk > 1e-5 { (0.7 / pk) * 32768.0 } else { 32768.0 };
        let scaled: Vec<f32> = pcm_16k.iter().map(|&x| x * scale).collect();

        let num_frames = (scaled.len() - self.frame_len) / self.frame_shift + 1;
        let mut feats = vec![0.0f32; num_frames * self.num_mels];
        let mut re = vec![0.0f32; self.fft_size];
        let mut im = vec![0.0f32; self.fft_size];
        let mut power = vec![0.0f32; self.num_freq_bins];

        for t in 0..num_frames {
            let start = t * self.frame_shift;
            let frame = &scaled[start..start + self.frame_len];

            // Remove DC offset
            let mean: f32 = frame.iter().sum::<f32>() / self.frame_len as f32;
            re.fill(0.0);
            im.fill(0.0);

            // Pre-emphasis (0.97) + Povey window
            let mut prev = frame[0] - mean;
            re[0] = (prev - 0.97 * prev) * self.povey_window[0];
            for i in 1..self.frame_len {
                let cur = frame[i] - mean;
                re[i] = (cur - 0.97 * prev) * self.povey_window[i];
                prev = cur;
            }

            // In-place radix-2 Cooley-Tukey FFT (N = 512)
            fft_radix2_inplace(&mut re, &mut im);

            for k in 0..self.num_freq_bins {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }

            let out_row = &mut feats[t * self.num_mels..(t + 1) * self.num_mels];
            for m in 0..self.num_mels {
                let filt = &self.mel_filters[m * self.num_freq_bins..(m + 1) * self.num_freq_bins];
                let mut acc = 0.0f32;
                for k in 0..self.num_freq_bins {
                    acc += filt[k] * power[k];
                }
                out_row[m] = acc.max(f32::EPSILON).ln();
            }
        }

        Ok((feats, num_frames))
    }

    fn apply_cmvn_inplace(&self, feats: &mut [f32], num_frames: usize) {
        if num_frames == 0 {
            return;
        }
        let mut col_mean = [0.0f64; 80];
        for t in 0..num_frames {
            let row = &feats[t * self.num_mels..(t + 1) * self.num_mels];
            for (m, &v) in row.iter().enumerate() {
                col_mean[m] += v as f64;
            }
        }
        for cm in &mut col_mean {
            *cm /= num_frames as f64;
        }
        for t in 0..num_frames {
            let row = &mut feats[t * self.num_mels..(t + 1) * self.num_mels];
            for (m, v) in row.iter_mut().enumerate() {
                *v -= col_mean[m] as f32;
            }
        }
    }

    /// Extract CMVN-normalized `[num_frames, 80]` Kaldi log-fbank features from 16 kHz mono audio.
    pub fn extract(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize), VadDiarError> {
        let (mut feats, num_frames) = self.extract_raw(pcm_16k)?;
        self.apply_cmvn_inplace(&mut feats, num_frames);
        Ok((feats, num_frames))
    }

    /// Extract active-speech-gated, CMVN-normalized `[active_frames, 80]` Kaldi log-fbank features.
    ///
    /// Filters out silence/pause frames *before* per-utterance CMVN mean subtraction so
    /// leading/trailing silence and mid-sentence pauses never bias CMVN or dilute CAM++ voiceprints.
    pub fn extract_active(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize), VadDiarError> {
        let (raw_feats, num_frames) = self.extract_raw(pcm_16k)?;
        let mask = compute_active_speech_mask_16k(pcm_16k, self.frame_len, self.frame_shift);
        let active_count = mask.iter().filter(|&&b| b).count();

        if active_count >= 15 && active_count < num_frames {
            let mut active_feats = Vec::with_capacity(active_count * self.num_mels);
            for (t, &is_act) in mask.iter().enumerate() {
                if is_act {
                    active_feats
                        .extend_from_slice(&raw_feats[t * self.num_mels..(t + 1) * self.num_mels]);
                }
            }
            self.apply_cmvn_inplace(&mut active_feats, active_count);
            return Ok((active_feats, active_count));
        }

        // If all frames are active (or clip is uniformly voiced/short), CMVN on all frames.
        let mut feats = raw_feats;
        self.apply_cmvn_inplace(&mut feats, num_frames);
        Ok((feats, num_frames))
    }
}

/// Standard iterative radix-2 Cooley-Tukey FFT for power-of-two lengths (used for 512-pt Kaldi FFT).
fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let wlen_r = ang.cos() as f32;
        let wlen_i = ang.sin() as f32;
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

// ---------------------------------------------------------------------------
// WeSpeaker CAM++ Large Margin Speaker Embedding Runner (`voxceleb_CAM++_LM.onnx`)

/// Default fixed time-frame window (`200` Kaldi frames ≈ 2.02 s at 10 ms shift) for
/// fully optimized concrete-shape `tract-onnx` CAM++_LM execution.
pub const CAMPP_DEFAULT_FRAMES: usize = 200;

/// Pure-Rust CPU speaker voiceprint extractor running `voxceleb_CAM++_LM.onnx` via `tract-onnx`.
pub struct CamPlusPlusExtractor {
    plan: RunnablePlan,
    fbank: KaldiFbank80,
    fixed_frames: usize,
}

/// Symmetric mirror/reflection index (triangle wave) for C0-continuous short-clip padding
/// without wraparound spectral jump discontinuities.
#[inline]
fn mirror_pad_index(t: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let p = t % period;
    if p < len {
        p
    } else {
        period - p
    }
}

impl CamPlusPlusExtractor {
    /// Load `voxceleb_CAM++_LM.onnx` using a concrete time dimension (`fixed_frames = 200` ≈ 2.0 s)
    /// so `tract-onnx` optimizes all convolutions and CAM pooling layers without symbolic
    /// broadcast-slice ambiguity. Shorter active-speech clips use mirror/reflection padding;
    /// longer utterances average L2-normalized embeddings across multiple overlapping active-speech
    /// windows covering start/middle/end.
    pub fn from_onnx_path<P: AsRef<Path>>(path: P) -> Result<Self, VadDiarError> {
        Self::from_onnx_path_with_frames(path, CAMPP_DEFAULT_FRAMES)
    }

    /// Load `voxceleb_CAM++_LM.onnx` compiled for an exact number of Kaldi frames `num_frames`.
    pub fn from_onnx_path_with_frames<P: AsRef<Path>>(
        path: P,
        num_frames: usize,
    ) -> Result<Self, VadDiarError> {
        let model = tract_onnx::onnx()
            .model_for_path(path.as_ref())?
            .with_input_fact(0, f32::fact([1, num_frames, 80]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            plan: model,
            fbank: KaldiFbank80::new_16k(),
            fixed_frames: num_frames,
        })
    }

    fn run_single_window(&self, window_feats: &[f32]) -> Result<Vec<f32>, VadDiarError> {
        let input = Tensor::from_shape(&[1, self.fixed_frames, 80], window_feats)?;
        let outputs = self.plan.run(tvec!(input.into()))?;
        let raw_emb: Vec<f32> = outputs[0].to_array_view::<f32>()?.iter().copied().collect();
        let norm = raw_emb
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if norm < 1e-8 || !norm.is_finite() {
            return Err(VadDiarError::Tract(
                "CAM++ produced degenerate zero/NaN embedding".into(),
            ));
        }
        let inv = (1.0 / norm) as f32;
        Ok(raw_emb.into_iter().map(|x| x * inv).collect())
    }

    /// Extract a 512-dim L2-normalized speaker voiceprint from mono 16 kHz speech (`>= 0.40s`).
    ///
    /// Applies active-speech energy gating *before* CMVN so silence/pauses never skew features,
    /// symmetric mirror/reflection padding for short clips, and multi-window L2-averaged pooling
    /// (up to 3 windows covering start/middle/end) for utterances longer than ~2.2 s of active speech.
    pub fn extract_embedding(&self, pcm_16k: &[f32]) -> Result<Vec<f32>, VadDiarError> {
        if pcm_16k.len() < CAMPP_MIN_SAMPLES {
            return Err(VadDiarError::InvalidInput(format!(
                "CAM++ requires at least {CAMPP_MIN_SAMPLES} samples (0.40s), got {}",
                pcm_16k.len()
            )));
        }
        let rms = (pcm_16k.iter().map(|&x| (x * x) as f64).sum::<f64>() / pcm_16k.len() as f64)
            .sqrt();
        let active_s = active_speech_duration_secs(pcm_16k);
        if rms < 0.003 && active_s < 0.20 {
            return Err(VadDiarError::InvalidInput(format!(
                "audio clip too quiet for voiceprint extraction (rms={rms:.5}, active={active_s:.2}s)"
            )));
        }

        let (active_feats, active_frames) = self.fbank.extract_active(pcm_16k)?;
        if active_frames < 15 {
            return Err(VadDiarError::InvalidInput(format!(
                "too few active Kaldi fbank frames ({active_frames} < 15)"
            )));
        }

        let target = self.fixed_frames;
        if active_frames <= target {
            if active_frames == target {
                return self.run_single_window(&active_feats);
            }
            // Symmetric mirror/reflection padding (smooth turnarounds, zero jump discontinuities)
            let mut padded = Vec::with_capacity(target * 80);
            for t in 0..target {
                let src_t = mirror_pad_index(t, active_frames);
                padded.extend_from_slice(&active_feats[src_t * 80..(src_t + 1) * 80]);
            }
            return self.run_single_window(&padded);
        }

        // Multi-window active-speech extraction for longer utterances (> 2.2s active speech)
        let starts: Vec<usize> = if active_frames <= target + 20 {
            vec![(active_frames - target) / 2]
        } else if active_frames <= target * 2 + 40 {
            vec![0, active_frames - target]
        } else {
            vec![0, (active_frames - target) / 2, active_frames - target]
        };

        let mut acc = vec![0.0f64; CAMPP_EMBEDDING_DIM];
        let mut count = 0usize;
        for start in starts {
            let slice = &active_feats[start * 80..(start + target) * 80];
            let emb = self.run_single_window(slice)?;
            for (dst, &v) in acc.iter_mut().zip(emb.iter()) {
                *dst += v as f64;
            }
            count += 1;
        }
        if count == 0 {
            return Err(VadDiarError::Tract("CAM++ extracted zero windows".into()));
        }
        let norm = acc.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm < 1e-8 || !norm.is_finite() {
            return Err(VadDiarError::Tract(
                "CAM++ pooled embedding norm degenerate".into(),
            ));
        }
        let inv = 1.0 / norm;
        Ok(acc.into_iter().map(|x| (x * inv) as f32).collect())
    }
}

/// Cosine similarity between two equal-length speaker embeddings.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-12 {
        (dot / denom) as f32
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_asr::read_wav_mono_resampled;
    use crate::safetensors::find_hf_cached_file;
    use std::path::PathBuf;
    use std::time::Instant;

    fn repo_root() -> Option<PathBuf> {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        Some(crate_dir.parent()?.parent()?.to_path_buf())
    }

    fn sample_speech_wav() -> Option<PathBuf> {
        let dir = repo_root()?.join("before-after-samples");
        let preferred = dir.join("6 DeepFilterNet demo clip - B after Voice.wav");
        if preferred.is_file() {
            return Some(preferred);
        }
        let alt = dir.join("1 YOUR VOICE + typing, USB mic - B after Voice.wav");
        if alt.is_file() {
            return Some(alt);
        }
        None
    }

    #[test]
    fn kaldi_fbank80_produces_zero_mean_finite_features() {
        let fbank = KaldiFbank80::default();
        let tone: Vec<f32> = (0..16_000)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
            .collect();
        let (feats, n_frames) = fbank.extract(&tone).expect("extract Kaldi 80-bin fbank");
        assert_eq!(n_frames, 98); // (16000 - 400) / 160 + 1
        assert_eq!(feats.len(), n_frames * 80);
        assert!(feats.iter().all(|v| v.is_finite()));
        // Verify CMVN per-channel mean is ~0
        for m in 0..80 {
            let mean: f32 = (0..n_frames).map(|t| feats[t * 80 + m]).sum::<f32>() / n_frames as f32;
            assert!(mean.abs() < 1e-4, "channel {m} CMVN mean not centered: {mean}");
        }
    }

    #[test]
    fn silero_vad_pure_rust_tract_onnx_silence_vs_real_speech() {
        let Some(root) = repo_root() else {
            return;
        };
        let onnx_path = root.join("assets").join("silero_vad.onnx");
        if !onnx_path.is_file() {
            eprintln!("Skipping Silero VAD test: assets/silero_vad.onnx not found");
            return;
        }

        let mut vad = SileroVad::from_onnx_path(&onnx_path).expect("load assets/silero_vad.onnx via tract-onnx");

        // 1. Pure silence must yield near-zero speech probability
        let silence = [0.0f32; SILERO_WINDOW_SAMPLES];
        let mut max_sil = 0.0f32;
        for _ in 0..10 {
            let p = vad.process_frame_512(&silence).expect("run silence frame");
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            max_sil = max_sil.max(p);
        }
        assert!(max_sil < 0.15, "expected silence VAD prob < 0.15, got {max_sil:.4}");

        // 2. Real speech WAV + frame latency measurement
        let Some(wav_path) = sample_speech_wav() else {
            return;
        };
        let (pcm_16k, _) = read_wav_mono_resampled(&wav_path, 16_000).expect("read speech WAV");
        let clip_len = pcm_16k.len().min(48_000); // up to 3 seconds (~93 frames)
        let t0 = Instant::now();
        let probs = vad.detect_frames(&pcm_16k[..clip_len]).expect("run VAD on real speech");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_frame = elapsed_ms / probs.len().max(1) as f64;
        let max_speech = probs.iter().copied().fold(0.0f32, f32::max);
        let speech_frames = probs.iter().filter(|&&p| p >= 0.5).count();

        eprintln!(
            "[SileroVad tract-onnx CPU] {} frames in {:.2} ms ({:.3} ms/frame), max_prob={:.4}, speech_frames={}",
            probs.len(),
            elapsed_ms,
            ms_per_frame,
            max_speech,
            speech_frames
        );
        assert!(
            max_speech > 0.5,
            "expected real speech clip to trigger Silero VAD > 0.5, got max={max_speech:.4}"
        );

        // 3. Verify additive `from_onnx_bytes` matches `from_onnx_path`
        let raw_bytes = std::fs::read(&onnx_path).expect("read silero_vad.onnx bytes");
        let mut vad_mem =
            SileroVad::from_onnx_bytes(&raw_bytes).expect("load silero_vad.onnx from memory bytes");
        let mem_sil = vad_mem.process_frame_512(&silence).expect("run silence frame from bytes");
        assert!(mem_sil.is_finite() && mem_sil < 0.15);
    }

    #[test]
    fn campp_lm_pure_rust_tract_onnx_speaker_embedding() {
        let Some(onnx_path) = find_hf_cached_file(
            "models--Wespeaker--wespeaker-voxceleb-campplus-LM",
            "voxceleb_CAM++_LM.onnx",
        ) else {
            eprintln!("Skipping CAM++ test: voxceleb_CAM++_LM.onnx not found in HF cache");
            return;
        };
        let Some(wav_path) = sample_speech_wav() else {
            return;
        };

        let extractor = CamPlusPlusExtractor::from_onnx_path(&onnx_path)
            .expect("load voxceleb_CAM++_LM.onnx via tract-onnx");
        let (pcm_16k, _) = read_wav_mono_resampled(&wav_path, 16_000).expect("read speech WAV");
        assert!(pcm_16k.len() >= 32_000, "need >= 2s of speech for 2-segment self-consistency");

        // Use up to 5s per half so leading silence (e.g. 1.4s in DeepFilterNet demo clip)
        // never leaves the first half with < 0.6s of active speech.
        let mid = (pcm_16k.len() / 2).min(80_000);
        let t0 = Instant::now();
        let emb_a = extractor
            .extract_embedding(&pcm_16k[..mid])
            .expect("extract CAM++ embedding A");
        let emb_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let emb_b = extractor
            .extract_embedding(&pcm_16k[mid..(mid * 2).min(pcm_16k.len())])
            .expect("extract CAM++ embedding B");

        assert_eq!(emb_a.len(), CAMPP_EMBEDDING_DIM);
        assert_eq!(emb_b.len(), CAMPP_EMBEDDING_DIM);
        let norm_a: f32 = emb_a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_a - 1.0).abs() < 1e-4, "embedding not L2-normalized: {norm_a}");
        let sim = cosine_similarity(&emb_a, &emb_b);
        eprintln!(
            "[CAM++_LM tract-onnx CPU] 512-dim voiceprint in {:.1} ms, same-speaker cos={:.4}",
            emb_ms, sim
        );
        assert!(
            sim > 0.30,
            "same-speaker two-half CAM++ cosine similarity unexpectedly low: {sim:.4}"
        );
    }

    #[test]
    fn active_speech_duration_and_mirror_padding_helpers() {
        // Pure silence -> 0.0s active speech
        let silence = vec![0.0f32; 16_000];
        assert_eq!(active_speech_duration_secs(&silence), 0.0);

        // 0.5s silence + 1.0s voiced tone + 0.5s silence -> ~1.0s active speech (not 2.0s!)
        let mut mixed = vec![0.0f32; 8_000];
        for i in 0..16_000 {
            mixed.push(0.25 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin());
        }
        mixed.extend(vec![0.0f32; 8_000]);
        let act = active_speech_duration_secs(&mixed);
        assert!(
            (0.95..=1.15).contains(&act),
            "expected ~1.0s active speech in 2.0s padded clip, got {act:.3}s"
        );

        // extract_active must drop silence frames and still produce zero-mean CMVN features
        let fbank = KaldiFbank80::new_16k();
        let (feats, n_act) = fbank.extract_active(&mixed).expect("extract_active");
        assert!(n_act >= 95 && n_act <= 115, "unexpected active frame count {n_act}");
        for m in 0..80 {
            let mean: f32 = (0..n_act).map(|t| feats[t * 80 + m]).sum::<f32>() / n_act as f32;
            assert!(mean.abs() < 1e-4, "active CMVN channel {m} mean={mean}");
        }

        // Quiet USB/headset mic speech (-36 dBFS) must preserve full active speech duration,
        // while near-silence noise floor (< 0.004 p95) must remain 0.0s.
        let quiet_noise = vec![0.0005f32; 16_000];
        assert_eq!(active_speech_duration_secs(&quiet_noise), 0.0);
        let mut quiet_mic = vec![0.0f32; 8_000];
        for i in 0..16_000 {
            // Modulated quiet voiced envelope (p95 ~ 0.014, soft syllables down to ~0.002)
            let env = if (i / 1_600) % 2 == 0 { 0.020 } else { 0.003 };
            quiet_mic
                .push(env * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin());
        }
        quiet_mic.extend(vec![0.0f32; 8_000]);
        let quiet_act = active_speech_duration_secs(&quiet_mic);
        assert!(
            (0.95..=1.15).contains(&quiet_act),
            "expected ~1.0s active speech on quiet USB mic clip, got {quiet_act:.3}s"
        );

        // Mirror pad index must be C0-continuous (adjacent steps differ by at most 1)
        let seq: Vec<usize> = (0..25).map(|t| mirror_pad_index(t, 5)).collect();
        assert_eq!(&seq[..10], &[0, 1, 2, 3, 4, 3, 2, 1, 0, 1]);
        for w in seq.windows(2) {
            assert!(w[0].abs_diff(w[1]) <= 1, "jump discontinuity in mirror_pad_index: {w:?}");
        }
    }
}
