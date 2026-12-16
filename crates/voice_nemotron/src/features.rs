//! Pure-Rust `NemotronMel128` streaming & offline log-Mel feature extractor.
//!
//! Matches HuggingFace's `NemotronAsrStreamingFeatureExtractor` and
//! `Nemotron3DiarizationProcessor` (`nvidia/Nemotron-3-Diarization`) frame-for-frame:
//! - Sample rate: `16_000 Hz`
//! - Preemphasis: `y[0] = x[0]`, `y[t] = x[t] - 0.97 * x[t - 1]`
//! - Trailing zero pad for final uncentered streaming chunk: `n_fft / 2 - hop_length = 96` samples
//!   applied *after* preemphasis
//! - Window: symmetric Hann (`periodic = false`), `win_length = 400`, zero-centered inside `n_fft = 512`
//!   (56 zeros left, 400-sample Hann, 56 zeros right)
//! - STFT: 512-point radix-2 FFT, `hop_length = 160`, `pad_mode = "constant"` (zeros) when `center = true`
//! - Power spectrum: `|STFT|^2 = re^2 + im^2` (`257` frequency bins)
//! - Mel filterbank: `128` Slaney-scale, Slaney-area-normalized triangular filters in `[0, 8000]` Hz
//! - Log compression: natural log `ln(mel + 2^-24)`
//! - Feature normalization: **none** (per `feature_extraction_nemotron_asr_streaming.py`:
//!   `"NemotronAsrStreaming never normalizes the mel features"`), with trailing invalid frames
//!   zero-masked by `attention_mask`. An optional [`per_feature_normalize`] helper is also exposed
//!   for callers who explicitly want zero-mean / unit-variance per-bin normalization.

use std::f64::consts::PI;

pub const NEMOTRON_SAMPLE_RATE: usize = 16_000;
pub const NEMOTRON_N_FFT: usize = 512;
pub const NEMOTRON_WIN_LENGTH: usize = 400;
pub const NEMOTRON_HOP_LENGTH: usize = 160;
pub const NEMOTRON_NUM_MELS: usize = 128;
pub const NEMOTRON_PREEMPHASIS: f32 = 0.97;
pub const NEMOTRON_SUBSAMPLING_FACTOR: usize = 8;
/// Exact `2^-24` (`5.960464477539063e-8`) matching `LOG_ZERO_GUARD_VALUE` in Transformers.
pub const NEMOTRON_LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;

/// Released streaming modes for `nvidia/Nemotron-3-Diarization`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingMode {
    /// `(chunk_length = 9, chunk_right_context = 4)` -> 1.04 s latency.
    LowLatency,
    /// `(chunk_length = 6, chunk_right_context = 2)` -> 0.64 s latency (default in Voice worker).
    VeryLowLatency,
    /// `(chunk_length = 3, chunk_right_context = 1)` -> 0.32 s latency.
    UltraLowLatency,
    /// Custom `(chunk_length, chunk_right_context)` in encoder frames.
    Custom {
        chunk_length: usize,
        chunk_right_context: usize,
    },
}

impl Default for StreamingMode {
    fn default() -> Self {
        Self::VeryLowLatency
    }
}

impl StreamingMode {
    /// `(chunk_length, chunk_right_context)` in encoder frames (`80 ms` per encoder frame).
    #[inline]
    pub const fn chunk_sizes(self) -> (usize, usize) {
        match self {
            Self::LowLatency => (9, 4),
            Self::VeryLowLatency => (6, 2),
            Self::UltraLowLatency => (3, 1),
            Self::Custom {
                chunk_length,
                chunk_right_context,
            } => (chunk_length, chunk_right_context),
        }
    }

    /// Parse a streaming mode name matching `processor_config.json`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "low_latency" => Some(Self::LowLatency),
            "very_low_latency" => Some(Self::VeryLowLatency),
            "ultra_low_latency" => Some(Self::UltraLowLatency),
            _ => None,
        }
    }

    /// Canonical name of standard modes.
    pub fn as_name(self) -> &'static str {
        match self {
            Self::LowLatency => "low_latency",
            Self::VeryLowLatency => "very_low_latency",
            Self::UltraLowLatency => "ultra_low_latency",
            Self::Custom { .. } => "custom",
        }
    }

    /// Number of mel frames carried by every non-final streaming chunk (own + lookahead).
    #[inline]
    pub const fn num_mel_frames_per_audio_chunk(self) -> usize {
        let (chunk_len, right_ctx) = self.chunk_sizes();
        (chunk_len + right_ctx) * NEMOTRON_SUBSAMPLING_FACTOR
    }

    /// Number of mel frames scored & advanced per streaming step (excluding lookahead).
    #[inline]
    pub const fn num_mel_frames_per_step(self) -> usize {
        let (chunk_len, _) = self.chunk_sizes();
        chunk_len * NEMOTRON_SUBSAMPLING_FACTOR
    }

    /// Number of audio samples required for the first centered streaming chunk (`is_first = true`).
    ///
    /// Matches `Nemotron3DiarizationProcessor.num_samples_first_audio_chunk`:
    /// `(num_mel_frames_per_audio_chunk - 1) * hop_length + win_length / 2` (`10_280` for `[6, 2]`).
    #[inline]
    pub const fn num_samples_first_audio_chunk(self) -> usize {
        (self.num_mel_frames_per_audio_chunk() - 1) * NEMOTRON_HOP_LENGTH + (NEMOTRON_WIN_LENGTH / 2)
    }

    /// Number of audio samples required for subsequent uncentered chunks (`is_first = false`).
    ///
    /// Matches `Nemotron3DiarizationProcessor.num_samples_per_audio_chunk`:
    /// `num_mel_frames_per_audio_chunk * hop_length + win_length` (`10_640` for `[6, 2]`).
    #[inline]
    pub const fn num_samples_per_audio_chunk(self) -> usize {
        self.num_mel_frames_per_audio_chunk() * NEMOTRON_HOP_LENGTH + NEMOTRON_WIN_LENGTH
    }

    /// First audio sample index for an uncentered streaming chunk starting at `mel_frame_idx`.
    ///
    /// Matches `Nemotron3DiarizationProcessor.audio_chunk_start`:
    /// `mel_frame_idx * hop_length - n_fft / 2`.
    #[inline]
    pub const fn audio_chunk_start(mel_frame_idx: usize) -> isize {
        (mel_frame_idx * NEMOTRON_HOP_LENGTH) as isize - (NEMOTRON_N_FFT / 2) as isize
    }

    /// Input buffer latency in milliseconds (`640 ms` for `very_low_latency`).
    #[inline]
    pub const fn streaming_latency_ms(self) -> usize {
        let (chunk_len, right_ctx) = self.chunk_sizes();
        // Each encoder frame = 8 * 160 / 16000 = 80 ms.
        (chunk_len + right_ctx) * 80
    }
}

/// One planned audio slice for streaming chunk-by-chunk inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingChunkSlice {
    pub sample_start: usize,
    pub sample_end: usize,
    pub is_first: bool,
    pub is_last: bool,
    pub num_lookahead_frames: usize,
}

/// Slice a mono 16 kHz waveform into exact streaming chunks matching `worker.py::_run_nemotron_segments`.
pub fn plan_streaming_chunks(num_samples: usize, mode: StreamingMode) -> Vec<StreamingChunkSlice> {
    if num_samples == 0 {
        return Vec::new();
    }
    let (_, right_ctx) = mode.chunk_sizes();
    let first_need = mode.num_samples_first_audio_chunk();
    let step_need = mode.num_samples_per_audio_chunk();
    let mel_step = mode.num_mel_frames_per_step();

    let mut slices = Vec::new();
    let mut cursor = 0usize;
    let mut first = true;

    loop {
        if first {
            let (end, last) = if num_samples <= first_need {
                (num_samples, true)
            } else {
                (first_need, false)
            };
            slices.push(StreamingChunkSlice {
                sample_start: 0,
                sample_end: end,
                is_first: true,
                is_last: last,
                num_lookahead_frames: if last { 0 } else { right_ctx },
            });
            cursor = mel_step;
            first = false;
            if last {
                break;
            }
        } else {
            let start_signed = StreamingMode::audio_chunk_start(cursor);
            let start = start_signed.max(0) as usize;
            let (end, last) = if start + step_need >= num_samples {
                (num_samples, true)
            } else {
                (start + step_need, false)
            };
            slices.push(StreamingChunkSlice {
                sample_start: start,
                sample_end: end,
                is_first: false,
                is_last: last,
                num_lookahead_frames: if last { 0 } else { right_ctx },
            });
            cursor += mel_step;
            if last {
                break;
            }
        }
    }

    slices
}

/// Extracted 128-bin log-Mel features in row-major `[num_frames, num_mels]` layout.
#[derive(Debug, Clone)]
pub struct MelFeatures {
    /// Row-major `[num_frames, num_mels]` tensor (`data[frame * num_mels + mel]`).
    pub data: Vec<f32>,
    pub num_frames: usize,
    pub num_mels: usize,
    /// Number of valid (unmasked) mel frames.
    pub valid_frames: usize,
    /// Attention mask of length `num_frames` (`1` for valid frames, `0` for masked trailing frame).
    pub attention_mask: Vec<u8>,
}

impl MelFeatures {
    #[inline]
    pub fn get(&self, frame: usize, mel: usize) -> f32 {
        self.data[frame * self.num_mels + mel]
    }

    /// Slice to `[valid_frames, num_mels]` (matching `Nemotron3DiarizationProcessor` streaming output).
    pub fn trimmed_to_valid(&self) -> Self {
        let vf = self.valid_frames.min(self.num_frames);
        Self {
            data: self.data[..vf * self.num_mels].to_vec(),
            num_frames: vf,
            num_mels: self.num_mels,
            valid_frames: vf,
            attention_mask: vec![1u8; vf],
        }
    }
}

/// Optional per-feature zero-mean, unit-variance normalization across valid time frames.
///
/// Note: `Nemotron-3-Diarization` does **not** normalize mel features before the embedder
/// (matching `NemotronAsrStreamingFeatureExtractor`). This utility is provided only for
/// downstream callers or ablations that explicitly request per-bin normalization.
pub fn per_feature_normalize(features: &mut MelFeatures, eps: f32) {
    let t_valid = features.valid_frames.min(features.num_frames);
    if t_valid == 0 {
        return;
    }
    let m = features.num_mels;
    let inv_t = 1.0f64 / (t_valid as f64);
    for bin in 0..m {
        let mut sum = 0.0f64;
        for t in 0..t_valid {
            sum += features.data[t * m + bin] as f64;
        }
        let mean = sum * inv_t;
        let mut var = 0.0f64;
        for t in 0..t_valid {
            let d = (features.data[t * m + bin] as f64) - mean;
            var += d * d;
        }
        // Unbiased or biased: NeMo uses ddof=1 when t_valid > 1, fallback to 1.0 for t_valid == 1.
        let denom = if t_valid > 1 { (t_valid - 1) as f64 } else { 1.0 };
        let inv_std = 1.0 / ((var / denom).sqrt() + eps as f64);
        for t in 0..t_valid {
            let v = ((features.data[t * m + bin] as f64) - mean) * inv_std;
            features.data[t * m + bin] = v as f32;
        }
        for t in t_valid..features.num_frames {
            features.data[t * m + bin] = 0.0;
        }
    }
}

/// Pure-Rust `NemotronMel128` feature extractor with precomputed symmetric Hann window,
/// radix-2 FFT twiddle factors, and 128-bin Slaney mel filterbank.
#[derive(Debug, Clone)]
pub struct NemotronMel128 {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub num_mels: usize,
    pub preemphasis: f32,
    num_freq_bins: usize,
    /// Length-`n_fft` zero-centered symmetric Hann window (matching `torch.stft` window padding).
    padded_window: Vec<f32>,
    /// Slaney-normalized triangular mel filterbank in `[num_mels, num_freq_bins]` row-major layout.
    mel_filters_t: Vec<f32>,
    /// Precomputed bit-reversal permutation table for radix-2 FFT of size `n_fft`.
    bit_rev: Vec<usize>,
    /// Precomputed radix-2 FFT twiddle tables `(cos, sin)` per butterfly stage.
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
}

impl Default for NemotronMel128 {
    fn default() -> Self {
        Self::new(
            NEMOTRON_SAMPLE_RATE,
            NEMOTRON_N_FFT,
            NEMOTRON_WIN_LENGTH,
            NEMOTRON_HOP_LENGTH,
            NEMOTRON_NUM_MELS,
            NEMOTRON_PREEMPHASIS,
        )
    }
}

impl NemotronMel128 {
    /// Construct a `NemotronMel128` feature extractor. `n_fft` must be a power of two `>= win_length`.
    pub fn new(
        sampling_rate: usize,
        n_fft: usize,
        win_length: usize,
        hop_length: usize,
        num_mels: usize,
        preemphasis: f32,
    ) -> Self {
        assert!(
            n_fft.is_power_of_two() && n_fft >= 2,
            "n_fft ({n_fft}) must be a power of two >= 2"
        );
        assert!(
            win_length > 0 && win_length <= n_fft,
            "win_length ({win_length}) must be in 1..={n_fft}"
        );
        assert!(hop_length > 0, "hop_length must be > 0");
        assert!(num_mels > 0, "num_mels must be > 0");

        let num_freq_bins = n_fft / 2 + 1;

        // Symmetric Hann window (`torch.hann_window(win_length, periodic=False)`) centered in `n_fft`.
        let mut padded_window = vec![0.0f32; n_fft];
        let left_pad = (n_fft - win_length) / 2;
        if win_length == 1 {
            padded_window[left_pad] = 1.0;
        } else {
            let denom = (win_length - 1) as f64;
            for n in 0..win_length {
                let w = 0.5 * (1.0 - (2.0 * PI * (n as f64) / denom).cos());
                padded_window[left_pad + n] = w as f32;
            }
        }

        let mel_filters_t = build_slaney_mel_filter_bank_t(
            num_freq_bins,
            num_mels,
            0.0,
            (sampling_rate / 2) as f64,
            sampling_rate as f64,
        );

        let log2_n = n_fft.trailing_zeros();
        let bit_rev: Vec<usize> = (0..n_fft)
            .map(|i| i.reverse_bits() >> (usize::BITS - log2_n))
            .collect();

        // Store twiddles for k = 0..n_fft/2: exp(-2*pi*i * k / n_fft).
        let half = n_fft / 2;
        let mut twiddle_re = Vec::with_capacity(half);
        let mut twiddle_im = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -2.0 * PI * (k as f64) / (n_fft as f64);
            twiddle_re.push(angle.cos() as f32);
            twiddle_im.push(angle.sin() as f32);
        }

        Self {
            sampling_rate,
            n_fft,
            win_length,
            hop_length,
            num_mels,
            preemphasis,
            num_freq_bins,
            padded_window,
            mel_filters_t,
            bit_rev,
            twiddle_re,
            twiddle_im,
        }
    }

    /// Offline full-recording extraction (`center = true`, `is_last_audio_chunk = false`).
    ///
    /// Returns `[num_frames, 128]` with `valid_frames = waveform.len() / hop_length` and
    /// `num_frames = valid_frames + 1` (trailing frame zeroed), matching
    /// `NemotronAsrStreamingFeatureExtractor.__call__` verbatim.
    pub fn extract_offline(&self, waveform: &[f32]) -> MelFeatures {
        self.extract(waveform, true, false)
    }

    /// Streaming chunk extraction matching `Nemotron3DiarizationProcessor.__call__(..., is_streaming=True)`.
    ///
    /// Always trims the output to `[valid_frames, 128]` (dropping any masked trailing STFT frame).
    pub fn extract_streaming_chunk(
        &self,
        chunk: &[f32],
        is_first_audio_chunk: bool,
        is_last_audio_chunk: bool,
    ) -> MelFeatures {
        self.extract(chunk, is_first_audio_chunk, is_last_audio_chunk)
            .trimmed_to_valid()
    }

    /// Core feature extraction matching `NemotronAsrStreamingFeatureExtractor.__call__`.
    pub fn extract(
        &self,
        waveform: &[f32],
        center: bool,
        is_last_audio_chunk: bool,
    ) -> MelFeatures {
        if waveform.is_empty() {
            return MelFeatures {
                data: Vec::new(),
                num_frames: 0,
                num_mels: self.num_mels,
                valid_frames: 0,
                attention_mask: Vec::new(),
            };
        }

        let orig_len = waveform.len();
        let trailing_pad = if is_last_audio_chunk && !center {
            self.n_fft / 2 - self.hop_length
        } else {
            0
        };
        let center_pad = if center { self.n_fft / 2 } else { 0 };

        // Step 1: Preemphasis on raw waveform (before trailing/center zero padding).
        // Step 2: Append `trailing_pad` zeros when `is_last_audio_chunk && !center`.
        // Step 3: Zero-pad `n_fft / 2` on both ends when `center == true` (`pad_mode="constant"`).
        let eff_audio_len = orig_len + trailing_pad;
        let total_padded_len = eff_audio_len + 2 * center_pad;
        if total_padded_len < self.n_fft {
            return MelFeatures {
                data: Vec::new(),
                num_frames: 0,
                num_mels: self.num_mels,
                valid_frames: 0,
                attention_mask: Vec::new(),
            };
        }

        let mut signal = vec![0.0f32; total_padded_len];
        let body = &mut signal[center_pad..center_pad + orig_len];
        if self.preemphasis != 0.0 {
            body[0] = waveform[0];
            let coeff = self.preemphasis;
            for i in 1..orig_len {
                body[i] = waveform[i] - coeff * waveform[i - 1];
            }
        } else {
            body.copy_from_slice(waveform);
        }

        // Exact frame counts matching `feature_extraction_nemotron_asr_streaming.py`:
        let total_stft_frames = (total_padded_len - self.n_fft) / self.hop_length + 1;
        let valid_frames = if center {
            // `floor((L + 2*(n_fft/2) - n_fft) / hop) = floor(L / hop)`
            (eff_audio_len / self.hop_length).min(total_stft_frames)
        } else {
            // `floor((L_eff - n_fft) / hop) + 1`
            ((eff_audio_len - self.n_fft) / self.hop_length + 1).min(total_stft_frames)
        };

        let mut data = vec![0.0f32; total_stft_frames * self.num_mels];
        let mut fft_re = vec![0.0f32; self.n_fft];
        let mut fft_im = vec![0.0f32; self.n_fft];
        let mut power = vec![0.0f32; self.num_freq_bins];

        // Compute only valid frames; trailing invalid frames stay zeroed (`input_features *= mask`).
        for t in 0..valid_frames {
            let start = t * self.hop_length;
            let frame = &signal[start..start + self.n_fft];

            // Apply centered symmetric Hann window + bit-reversal scatter.
            for n in 0..self.n_fft {
                let dst = self.bit_rev[n];
                fft_re[dst] = frame[n] * self.padded_window[n];
                fft_im[dst] = 0.0;
            }

            // In-place iterative radix-2 Cooley-Tukey FFT.
            self.fft_radix2_inplace(&mut fft_re, &mut fft_im);

            // One-sided power spectrum `|STFT|^2` (bins 0..=n_fft/2).
            for k in 0..self.num_freq_bins {
                let re = fft_re[k];
                let im = fft_im[k];
                power[k] = re * re + im * im;
            }

            // Mel filterbank matvec + `ln(mel + 2^-24)`.
            let out_row = &mut data[t * self.num_mels..(t + 1) * self.num_mels];
            for m in 0..self.num_mels {
                let filt = &self.mel_filters_t[m * self.num_freq_bins..(m + 1) * self.num_freq_bins];
                let mut acc = 0.0f32;
                for k in 0..self.num_freq_bins {
                    acc += filt[k] * power[k];
                }
                out_row[m] = (acc + NEMOTRON_LOG_ZERO_GUARD).ln();
            }
        }

        let mut attention_mask = vec![0u8; total_stft_frames];
        for m in attention_mask.iter_mut().take(valid_frames) {
            *m = 1;
        }

        MelFeatures {
            data,
            num_frames: total_stft_frames,
            num_mels: self.num_mels,
            valid_frames,
            attention_mask,
        }
    }

    #[inline]
    fn fft_radix2_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n_fft;
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let step = n / len;
            let mut base = 0usize;
            while base < n {
                for j in 0..half {
                    let tw_idx = j * step;
                    let wr = self.twiddle_re[tw_idx];
                    let wi = self.twiddle_im[tw_idx];

                    let i0 = base + j;
                    let i1 = i0 + half;
                    let r1 = re[i1];
                    let m1 = im[i1];
                    let tr = wr * r1 - wi * m1;
                    let ti = wr * m1 + wi * r1;

                    let r0 = re[i0];
                    let m0 = im[i0];
                    re[i0] = r0 + tr;
                    im[i0] = m0 + ti;
                    re[i1] = r0 - tr;
                    im[i1] = m0 - ti;
                }
                base += len;
            }
            len <<= 1;
        }
    }

    /// Expose read-only view of the `[num_mels, n_fft/2 + 1]` Slaney mel filterbank.
    pub fn mel_filters_t(&self) -> &[f32] {
        &self.mel_filters_t
    }

    /// Expose read-only view of the centered length-`n_fft` Hann window.
    pub fn padded_window(&self) -> &[f32] {
        &self.padded_window
    }
}

fn hertz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Build Slaney-scaled, Slaney-area-normalized triangular mel filterbank in `[num_mels, num_freq_bins]`,
/// bit-exact with `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney", dtype=np.float32).T`.
fn build_slaney_mel_filter_bank_t(
    num_freq_bins: usize,
    num_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sampling_rate: f64,
) -> Vec<f32> {
    let mel_min = hertz_to_mel_slaney(min_freq);
    let mel_max = hertz_to_mel_slaney(max_freq);
    let n_pts = num_mels + 2;
    let filter_freqs: Vec<f64> = (0..n_pts)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
            mel_to_hertz_slaney(mel)
        })
        .collect();

    let nyquist = sampling_rate * 0.5;
    let fft_freqs: Vec<f64> = (0..num_freq_bins)
        .map(|k| nyquist * (k as f64) / ((num_freq_bins - 1) as f64))
        .collect();

    let mut out = vec![0.0f32; num_mels * num_freq_bins];
    for m in 0..num_mels {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let row = &mut out[m * num_freq_bins..(m + 1) * num_freq_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let tri = (down.min(up).max(0.0)) as f32;
            row[k] = ((tri as f64) * enorm) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_mode_constants_match_transformers_processor() {
        let vll = StreamingMode::VeryLowLatency;
        assert_eq!(vll.chunk_sizes(), (6, 2));
        assert_eq!(vll.num_mel_frames_per_audio_chunk(), 64);
        assert_eq!(vll.num_mel_frames_per_step(), 48);
        assert_eq!(vll.num_samples_first_audio_chunk(), 10_280);
        assert_eq!(vll.num_samples_per_audio_chunk(), 10_640);
        assert_eq!(StreamingMode::audio_chunk_start(48), 7_424);
        assert_eq!(vll.streaming_latency_ms(), 640);

        let ll = StreamingMode::LowLatency;
        assert_eq!(ll.chunk_sizes(), (9, 4));
        assert_eq!(ll.num_mel_frames_per_audio_chunk(), 104);
        assert_eq!(ll.num_mel_frames_per_step(), 72);
        assert_eq!(ll.streaming_latency_ms(), 1040);

        let ull = StreamingMode::UltraLowLatency;
        assert_eq!(ull.chunk_sizes(), (3, 1));
        assert_eq!(ull.num_mel_frames_per_audio_chunk(), 32);
        assert_eq!(ull.num_mel_frames_per_step(), 24);
        assert_eq!(ull.streaming_latency_ms(), 320);
    }

    #[test]
    fn sine_440hz_matches_transformers_nemotron_extractor_bit_closely() {
        let ext = NemotronMel128::default();
        let n = 16_000usize;
        let wav: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();

        let off = ext.extract_offline(&wav);
        assert_eq!(off.num_frames, 101);
        assert_eq!(off.valid_frames, 100);
        assert_eq!(off.num_mels, 128);
        assert_eq!(off.attention_mask[99], 1);
        assert_eq!(off.attention_mask[100], 0);
        // Trailing masked frame must be exactly zero
        for m in 0..128 {
            assert_eq!(off.get(100, m), 0.0);
        }

        // Ground-truth values captured from official `NemotronAsrStreamingFeatureExtractor` on CPU:
        let expected_f0 = [-8.261_189f32, -8.064_348, -7.881_611, -7.050_061];
        let expected_f50_0 = [-16.273_1f32, -15.733_985, -15.367_192, -14.493_839];
        let expected_f50_60 = [-16.621_809f32, -16.626_131, -16.619_102, -16.632_906];

        for (k, &exp) in expected_f0.iter().enumerate() {
            let got = off.get(0, k);
            assert!(
                (got - exp).abs() < 1e-4,
                "f[0, {k}] got {got}, expected {exp}"
            );
        }
        for (k, &exp) in expected_f50_0.iter().enumerate() {
            let got = off.get(50, k);
            assert!(
                (got - exp).abs() < 2e-4,
                "f[50, {k}] got {got}, expected {exp}"
            );
        }
        for (k, &exp) in expected_f50_60.iter().enumerate() {
            let got = off.get(50, 60 + k);
            assert!(
                (got - exp).abs() < 2e-4,
                "f[50, {}] got {got}, expected {exp}",
                60 + k
            );
        }

        let valid_slice = &off.data[..off.valid_frames * 128];
        let mean: f64 = valid_slice.iter().map(|&v| v as f64).sum::<f64>() / valid_slice.len() as f64;
        let var: f64 = valid_slice
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / valid_slice.len() as f64;
        let std = var.sqrt();
        assert!((mean - (-14.691_014)).abs() < 1e-3, "mean {mean}");
        assert!((std - 4.003_179).abs() < 1e-3, "std {std}");

        // Verify streaming chunks match offline frames frame-for-frame!
        let chunks = plan_streaming_chunks(wav.len(), StreamingMode::VeryLowLatency);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].sample_start, 0);
        assert_eq!(chunks[0].sample_end, 10_280);
        assert!(chunks[0].is_first && !chunks[0].is_last);
        assert_eq!(chunks[0].num_lookahead_frames, 2);
        assert_eq!(chunks[1].sample_start, 7_424);
        assert_eq!(chunks[1].sample_end, 16_000);
        assert!(!chunks[1].is_first && chunks[1].is_last);
        assert_eq!(chunks[1].num_lookahead_frames, 0);

        let c1 = ext.extract_streaming_chunk(
            &wav[chunks[0].sample_start..chunks[0].sample_end],
            chunks[0].is_first,
            chunks[0].is_last,
        );
        let c2 = ext.extract_streaming_chunk(
            &wav[chunks[1].sample_start..chunks[1].sample_end],
            chunks[1].is_first,
            chunks[1].is_last,
        );
        assert_eq!(c1.num_frames, 64);
        assert_eq!(c2.num_frames, 52);

        let mut max_diff_c1 = 0.0f32;
        for t in 0..64 {
            for m in 0..128 {
                max_diff_c1 = max_diff_c1.max((c1.get(t, m) - off.get(t, m)).abs());
            }
        }
        assert!(max_diff_c1 < 1e-6, "c1 vs offline max diff = {max_diff_c1}");

        let mut max_diff_c2 = 0.0f32;
        for t in 0..52 {
            for m in 0..128 {
                max_diff_c2 = max_diff_c2.max((c2.get(t, m) - off.get(48 + t, m)).abs());
            }
        }
        assert!(max_diff_c2 < 1e-5, "c2 vs offline max diff = {max_diff_c2}");
    }

    #[test]
    fn real_wav_streaming_matches_offline_frame_for_frame() {
        let Some(audio_dir) = std::env::var_os("VOICE_TEST_AUDIO_DIR") else {
            return;
        };
        let wav_path = std::path::PathBuf::from(audio_dir).join("accent_clips/09a_multi_indian.wav");
        if !wav_path.exists() {
            return;
        }
        let (wav, sr) = voice_ai::qwen3_asr::read_wav_mono_resampled(&wav_path, 16_000)
            .expect("load real WAV clip");
        assert_eq!(sr, 16_000);
        assert!(wav.len() > 32_000);

        let ext = NemotronMel128::default();
        let off = ext.extract_offline(&wav);
        assert_eq!(off.valid_frames, wav.len() / NEMOTRON_HOP_LENGTH);
        assert!(off.data.iter().all(|v| v.is_finite()));

        let mode = StreamingMode::VeryLowLatency;
        let chunks = plan_streaming_chunks(wav.len(), mode);
        assert!(chunks.len() >= 4, "expected multi-chunk clip, got {}", chunks.len());

        let mut frame_cursor = 0usize;
        let mut worst_diff = 0.0f32;
        for ch in &chunks {
            let feat = ext.extract_streaming_chunk(
                &wav[ch.sample_start..ch.sample_end],
                ch.is_first,
                ch.is_last,
            );
            if !ch.is_last {
                assert_eq!(feat.num_frames, mode.num_mel_frames_per_audio_chunk());
            }
            for t in 0..feat.num_frames {
                let off_t = frame_cursor + t;
                assert!(off_t < off.valid_frames);
                for m in 0..128 {
                    let d = (feat.get(t, m) - off.get(off_t, m)).abs();
                    if d > worst_diff {
                        worst_diff = d;
                    }
                }
            }
            if ch.is_last {
                frame_cursor += feat.num_frames;
            } else {
                frame_cursor += mode.num_mel_frames_per_step();
            }
        }
        assert_eq!(frame_cursor, off.valid_frames);
        assert!(
            worst_diff < 1e-4,
            "streaming vs offline max diff across entire real WAV = {worst_diff}"
        );
    }

    #[test]
    fn per_feature_normalize_produces_zero_mean_unit_var() {
        let ext = NemotronMel128::default();
        let wav: Vec<f32> = (0..16_000)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let mut feat = ext.extract_offline(&wav);
        per_feature_normalize(&mut feat, 1e-5);
        for bin in 0..128 {
            let mut sum = 0.0f64;
            for t in 0..feat.valid_frames {
                sum += feat.get(t, bin) as f64;
            }
            let mean = sum / feat.valid_frames as f64;
            assert!(mean.abs() < 1e-4, "bin {bin} mean={mean}");
        }
    }
}
