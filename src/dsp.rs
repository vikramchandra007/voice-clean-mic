//! Small, allocation-free DSP building blocks used by the real-time engine.

use anyhow::{anyhow, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use std::sync::atomic::{AtomicU32, Ordering};

/// Second-order high-pass (RBJ cookbook, Butterworth Q). Used at 35 Hz to remove DC offset and
/// sub-sonic rumble (desk bumps, HVAC) before the network sees the signal. Below the lowest
/// fundamental of any adult voice, so it does not change how the voice sounds.
pub struct HighPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl HighPass {
    pub fn new(cutoff_hz: f32, rate: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / rate;
        let (sin, cos) = w0.sin_cos();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos) / 2.0) / a0,
            b1: (-(1.0 + cos)) / a0,
            b2: ((1.0 + cos) / 2.0) / a0,
            a1: (-2.0 * cos) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, buf: &mut [f32]) {
        // Transposed direct form II.
        for x in buf.iter_mut() {
            let y = self.b0 * *x + self.z1;
            self.z1 = self.b1 * *x - self.a1 * y + self.z2;
            self.z2 = self.b2 * *x - self.a2 * y;
            *x = y;
        }
        // Flush denormals that would otherwise slow the filter to a crawl in silence.
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
    }
}

/// "Pause cleaner": deepens the silence only in moments the noise-suppression network has
/// already judged to be noise. Per 10 ms block it compares the network's output energy with the
/// time-aligned input energy: where the network itself removed more than `start_db` (default
/// 12 dB), the leftover is pushed down further, up to `floor_db`. Wherever the network lets sound
/// through (speech), the gain is exactly 1. Opens instantly; closes only after 60 ms of noise.
#[derive(Clone)]
pub struct PauseCleaner {
    start_db: f32,
    full_db: f32,
    floor_db: f32,
    gain_db: f32,
    hold: f32,
}

impl PauseCleaner {
    pub fn new(floor_db: f32) -> Self {
        Self { start_db: -12.0, full_db: -24.0, floor_db, gain_db: 0.0, hold: 0.0 }
    }

    /// `input` = time-aligned network input, `out` = network output (modified in place).
    pub fn process(&mut self, input: &[f32], out: &mut [f32], block_s: f32) {
        let ei: f32 = input.iter().map(|x| x * x).sum::<f32>() + 1e-12;
        let eo: f32 = out.iter().map(|x| x * x).sum::<f32>() + 1e-12;
        let ratio_db = 10.0 * (eo / ei).log10();
        // 0 dB extra above start_db, floor_db extra below full_db, linear in between.
        let t = ((self.start_db - ratio_db) / (self.start_db - self.full_db)).clamp(0.0, 1.0);
        let target = t * self.floor_db;
        let from = self.gain_db;
        if target > self.gain_db {
            self.gain_db = target; // open instantly
            self.hold = 0.06;
        } else if self.hold > 0.0 {
            self.hold -= block_s;
        } else {
            self.gain_db += (target - self.gain_db) * (1.0 - (-block_s / 0.05).exp());
        }
        let to = self.gain_db;
        let n = out.len().max(1) as f32;
        let from = if to > from { to } else { from }; // opening: apply full gain to the whole block
        for (i, x) in out.iter_mut().enumerate() {
            let g = from + (to - from) * (i as f32 + 1.0) / n;
            *x *= 10f32.powf(g / 20.0);
        }
    }
}

/// Fixed delay line, used to keep the unprocessed ("Clean Mic off") signal time-aligned with the
/// processed one so switching between them is seamless.
#[derive(Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    pub fn new(delay: usize) -> Self {
        Self { buf: vec![0.0; delay.max(1)], pos: 0 }
    }

    /// Writes `input` and returns the samples from `delay` samples ago into `output`.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let n = self.buf.len();
        for (i, o) in input.iter().zip(output.iter_mut()) {
            *o = self.buf[self.pos];
            self.buf[self.pos] = *i;
            self.pos += 1;
            if self.pos == n {
                self.pos = 0;
            }
        }
    }
}

/// Safety peak limiter at the very end of the chain. Instant attack, smooth release.
/// Normal speech never reaches the ceiling, so it is inaudible in normal use; it only stops a
/// shout or a mic bump from hard-clipping in Discord.
pub struct Limiter {
    ceiling: f32,
    gain: f32,
    release: f32,
}

impl Limiter {
    pub fn new(rate: f32) -> Self {
        Self {
            ceiling: 0.966, // -0.3 dBFS
            gain: 1.0,
            release: 1.0 - (-1.0 / (0.080 * rate)).exp(), // 80 ms
        }
    }

    #[inline]
    pub fn process(&mut self, buf: &mut [f32]) {
        for x in buf.iter_mut() {
            let a = x.abs();
            let needed = if a * self.gain > self.ceiling { self.ceiling / a } else { 1.0 };
            if needed < self.gain {
                self.gain = needed;
            } else {
                self.gain += (1.0 - self.gain) * self.release;
                if self.gain > 1.0 {
                    self.gain = 1.0;
                }
                if a * self.gain > self.ceiling {
                    self.gain = self.ceiling / a;
                }
            }
            *x *= self.gain;
        }
    }
}

/// Lock-free f32 cell (stored as bits in an AtomicU32) for meters and controls.
#[derive(Default)]
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    pub fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }
    #[inline]
    pub fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    #[inline]
    pub fn store(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed)
    }
    /// Stores the max of the current and the new value (for peak meters).
    #[inline]
    pub fn fetch_max(&self, v: f32) {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            if f32::from_bits(cur) >= v {
                return;
            }
            match self.0.compare_exchange_weak(cur, v.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(c) => cur = c,
            }
        }
    }
    /// Returns the value and resets it to `v`.
    #[inline]
    pub fn swap(&self, v: f32) -> f32 {
        f32::from_bits(self.0.swap(v.to_bits(), Ordering::Relaxed))
    }
}

#[inline]
pub fn peak(buf: &[f32]) -> f32 {
    buf.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

/// Streaming mono sample-rate converter built on rubato's windowed-sinc resampler.
/// Accepts any number of input samples per call. Its ratio can be nudged on the fly
/// (`set_relative`) to follow clock drift between two audio devices, without audible artefacts.
pub struct StreamResampler {
    r: SincFixedIn<f32>,
    chunk: usize,
    pending: Vec<f32>,
    in_buf: Vec<Vec<f32>>,
    out_buf: Vec<Vec<f32>>,
    nominal_ratio: f64,
    current_rel: f64,
}

impl StreamResampler {
    /// `max_rel` = how far (relative) the ratio may later be adjusted, e.g. 1.01.
    pub fn new(from_rate: u32, to_rate: u32, chunk: usize, max_rel: f64) -> Result<Self> {
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = to_rate as f64 / from_rate as f64;
        let r = SincFixedIn::<f32>::new(ratio, max_rel, params, chunk, 1)
            .map_err(|e| anyhow!("resampler init: {e}"))?;
        let out_max = r.output_frames_max();
        Ok(Self {
            r,
            chunk,
            pending: Vec::with_capacity(chunk * 4),
            in_buf: vec![vec![0.0; chunk]],
            out_buf: vec![vec![0.0; out_max]],
            nominal_ratio: ratio,
            current_rel: 1.0,
        })
    }

    pub fn nominal_ratio(&self) -> f64 {
        self.nominal_ratio
    }

    /// Delay added by the resampler, in output samples.
    pub fn delay_out(&self) -> usize {
        self.r.output_delay()
    }

    pub fn set_relative(&mut self, rel: f64) {
        if (rel - self.current_rel).abs() > 1e-9 {
            if self.r.set_resample_ratio_relative(rel, true).is_ok() {
                self.current_rel = rel;
            }
        }
    }

    pub fn relative(&self) -> f64 {
        self.current_rel
    }

    /// Appends the resampled version of `input` to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let mut input = input;
        loop {
            // Fast path: feed directly from `input` when nothing is pending.
            let need = self.chunk - self.pending.len();
            if input.len() < need {
                self.pending.extend_from_slice(input);
                return;
            }
            let (now, rest) = input.split_at(need);
            input = rest;
            if self.pending.is_empty() {
                self.in_buf[0].copy_from_slice(now);
            } else {
                self.pending.extend_from_slice(now);
                self.in_buf[0].copy_from_slice(&self.pending);
                self.pending.clear();
            }
            match self.r.process_into_buffer(&self.in_buf, &mut self.out_buf, None) {
                Ok((_, n_out)) => out.extend_from_slice(&self.out_buf[0][..n_out]),
                Err(e) => log::error!("resampler: {e}"),
            }
        }
    }
}
