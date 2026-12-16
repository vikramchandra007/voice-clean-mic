//! The real-time engine.
//!
//! ```text
//!  microphone ──WASAPI──▶ [capture+process thread] ──ring──▶ [render thread] ──▶ CABLE Input (virtual mic)
//!                          downmix → 48 kHz → high-pass        ──ring──▶ [render thread] ──▶ headphones ("Hear myself")
//!                          → DeepFilterNet3 → on/off fade
//!                          → safety limiter → per-output
//!                            drift-compensating resampler
//! ```
//!
//! Every device has its own clock (a USB mic, VB-CABLE's software clock and your headphones all
//! tick at very slightly different speeds). Each output therefore has a resampler whose ratio is
//! steered by a PI controller that keeps that output's buffer at a small, constant fill level, so
//! the stream never crackles (underrun) and latency never creeps up (overrun) - even after hours.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};

use crate::audio::{self, Capture, ComGuard, Dir, ProAudioThread, Render};
use crate::denoise::{strength_to_atten_db, Denoiser, Model, MODEL_RATE};
use crate::dsp::{peak, AtomicF32, DelayLine, Limiter, StreamResampler};

/// Live controls (lock-free; read by the audio thread every 10 ms).
pub struct Controls {
    pub clean_enabled: AtomicBool,
    pub enhance: AtomicBool,
    pub strength: AtomicF32,       // 0..=100 %
    pub monitor_volume: AtomicF32, // linear gain, 1.0 = unity
    /// Enhance leveler gain learned for your voice (dB); saved so the next start is instant.
    pub enhance_gain_db: AtomicF32,
    /// When true, outgoing live voice translation taps clean mic and injects cloned TTS to Main.
    pub translate_outgoing: AtomicBool,
    /// When true (and translate_outgoing is on), raw mic is muted on Main so Discord hears only cloned TTS.
    pub translate_mute_raw: AtomicBool,
    /// When true, capture_loop feeds cleaned 48 kHz audio to the voice-clone reference recorder.
    pub recording_voice_ref: AtomicBool,
}

/// Commands to attach/detach lock-free ring buffers between the Pro Audio thread and the Translator.
pub enum TranslatorHookCmd {
    SetMicTap(Option<rtrb::Producer<f32>>),
    SetTtsPlay(Option<rtrb::Consumer<f32>>),
    SetRecTap(Option<rtrb::Producer<f32>>),
}

/// Live meters for the UI.
#[derive(Default)]
pub struct Meters {
    pub input_peak: AtomicF32,
    pub output_peak: AtomicF32,
    pub translated_peak: AtomicF32,
    pub dsp_ms_avg: AtomicF32,
    pub dsp_ms_max: AtomicF32,
    /// Slowest AI step since the last status report (read and reset by the supervisor).
    pub dsp_ms_peak: AtomicF32,
    pub frames: AtomicU64,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct EngineConfig {
    /// Microphone endpoint id; None = Windows default microphone.
    pub input: Option<String>,
    /// Where the cleaned voice goes (normally "CABLE Input"); None = nowhere.
    pub output: Option<String>,
    pub monitor_enabled: bool,
    /// "Hear myself" device; None = Windows default output.
    pub monitor: Option<String>,
    pub model: Model,
}

#[derive(Clone, Debug, Default)]
pub struct PortStatus {
    pub device: String,
    pub running: bool,
    pub error: Option<String>,
    /// Estimated mic-to-this-output latency.
    pub latency_ms: f32,
    pub underruns: u32,
    pub low_latency: bool,
    pub period_ms: f32,
    pub drift_ppm: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub running: bool,
    pub starting: bool,
    pub error: Option<String>,
    pub input_device: String,
    pub input_rate: u32,
    pub input_channels: usize,
    pub output: Option<PortStatus>,
    pub monitor: Option<PortStatus>,
}

// ---------------------------------------------------------------------------------------------
// Output ports

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PortKind {
    Main,
    Monitor,
}

/// State shared between an output's producer (process thread) and its render thread.
#[derive(Default)]
struct PortShared {
    failed: AtomicBool,
    error: Mutex<Option<String>>,
    device_name: Mutex<String>,
    running: AtomicBool,
    low_latency: AtomicBool,
    period_frames: AtomicU32,
    rate: AtomicU32,
    /// Smallest ring fill (frames) seen right after a render pull, over the last window.
    min_fill: AtomicU32,
    /// Measured: time a sample waits in our ring before the render thread takes it (ms).
    ring_ms: AtomicF32,
    /// Measured with the device clock: time from handing a sample to Windows until it plays (ms).
    write_to_play_ms: AtomicF32,
    stat_seq: AtomicU32,
    /// Safety reserve the controller aims for (frames). Grows after an underrun.
    target_fill: AtomicU32,
    underruns: AtomicU32,
    overflows: AtomicU32,
    resampler_delay: AtomicU32,
    ratio_ppm: AtomicF32,
    /// Diagnostics for underrun reports: longest gap between processed 10 ms blocks and the
    /// slowest AI step, both over the last 1-2 s (written by the processing thread).
    gap_ms_recent: AtomicF32,
    dsp_ms_recent: AtomicF32,
}

/// Producer side of an output, owned by the process thread.
struct OutputPort {
    id: u32,
    kind: PortKind,
    producer: rtrb::Producer<f32>,
    resampler: StreamResampler,
    shared: Arc<PortShared>,
    tmp: Vec<f32>,
    gain: f32,
    last_seq: u32,
    integral: f64,
    rate: f64,
    ring_ema: f64,
    last_push: Option<Instant>,
    win_start: Instant,
    win_gap: f32,
    win_dsp: f32,
    prev_gap: f32,
    prev_dsp: f32,
}

impl OutputPort {
    fn push(&mut self, hop: &[f32], controls: &Controls, dsp_ms: f32) {
        let now = Instant::now();
        if let Some(lp) = self.last_push {
            self.win_gap = self.win_gap.max(now.duration_since(lp).as_secs_f32() * 1000.0);
        }
        self.last_push = Some(now);
        self.win_dsp = self.win_dsp.max(dsp_ms);
        if now.duration_since(self.win_start) >= Duration::from_secs(1) {
            (self.prev_gap, self.prev_dsp) = (self.win_gap, self.win_dsp);
            (self.win_gap, self.win_dsp) = (0.0, 0.0);
            self.win_start = now;
        }
        self.shared.gap_ms_recent.store(self.win_gap.max(self.prev_gap));
        self.shared.dsp_ms_recent.store(self.win_dsp.max(self.prev_dsp));

        // --- clock-drift controller (PI on the buffer's safety reserve) ---
        // Only follows genuine clock drift (devices differ by at most a few hundred ppm). Large
        // offsets (start-up, hiccups) are removed by the render thread during silent moments, so
        // this loop stays gentle: at most +-0.05 % speed change, which is completely inaudible.
        let seq = self.shared.stat_seq.load(Ordering::Acquire);
        if seq != self.last_seq {
            self.last_seq = seq;
            let target = self.shared.target_fill.load(Ordering::Relaxed) as f64;
            let min_fill = self.shared.min_fill.load(Ordering::Relaxed) as f64;
            // Seconds of audio missing (+) or extra (-) in the buffer's low point.
            let e = ((target - min_fill) / self.rate).clamp(-0.005, 0.005);
            const KP: f64 = 0.2;
            const KI: f64 = 0.01;
            const MAX: f64 = 5e-4;
            let dt = 0.25;
            let p = KP * e;
            let new_i = (self.integral + e * dt).clamp(-MAX / KI, MAX / KI);
            // Anti-windup: stop integrating while the output is pinned at its limit.
            if (p + KI * new_i).abs() < MAX {
                self.integral = new_i;
            }
            let c = (p + KI * self.integral).clamp(-MAX, MAX);
            self.resampler.set_relative(1.0 + c);
            self.shared.ratio_ppm.store((c * 1e6) as f32);
        }

        self.tmp.clear();
        self.resampler.process(hop, &mut self.tmp);

        if self.kind == PortKind::Monitor {
            let target = controls.monitor_volume.load().clamp(0.0, 2.0);
            let n = self.tmp.len().max(1) as f32;
            let step = (target - self.gain) / n;
            for s in self.tmp.iter_mut() {
                self.gain += step;
                *s = (*s * self.gain).clamp(-1.0, 1.0);
            }
            self.gain = target;
        }

        // How long the first sample of this block will wait in the ring.
        let fill = self.producer.buffer().capacity() - self.producer.slots();
        self.ring_ema += 0.02 * (fill as f64 - self.ring_ema);
        self.shared.ring_ms.store((self.ring_ema * 1000.0 / self.rate) as f32);

        let n = self.tmp.len().min(self.producer.slots());
        if n < self.tmp.len() {
            self.shared.overflows.fetch_add(1, Ordering::Relaxed);
        }
        if n > 0 {
            if let Ok(chunk) = self.producer.write_chunk_uninit(n) {
                chunk.fill_from_iter(self.tmp[..n].iter().copied());
            }
        }
    }
}

enum PortCmd {
    Add(OutputPort),
    Remove(u32),
    TranslatorHook(TranslatorHookCmd),
}

/// Safety reserve of one output (frames kept in our ring at its lowest point).
///
/// Grows by 2 ms on every underrun (max 40 ms). Shrinks in two speeds:
/// * After a minute without underruns it returns quickly (1 ms every 5 s) to one step above the
///   last reserve that had held for a minute. A one-off stall (e.g. a few seconds of load while
///   Windows starts up) is then forgotten in minutes instead of adding up to 35 ms of delay
///   for hours, while a reserve that had genuinely become too small stays raised.
/// * Below that it shrinks slowly (0.5 ms every 2 minutes without underruns) towards the minimum.
///
/// Near misses count too: if the buffer's lowest level in a 250 ms window falls below half the
/// reserve (e.g. a game slows the AI step down), the reserve grows by one step *before* a dropout.
/// The extra audio is then built up inaudibly by the drift controller (max 0.05 % speed), so no
/// further near-miss raise happens until the buffer has reached the new level (or 8 s passed).
struct ReservePolicy {
    min: u32,
    max: u32,
    step: u32,
    fast: u32,
    slow: u32,
    target: u32,
    /// Reserve that last held for at least `CALM` without an underrun.
    calm: u32,
    last_underrun: Instant,
    last_shrink: Instant,
    /// Set after a near-miss raise until the buffer has grown to the new reserve.
    filling_since: Option<Instant>,
    near_misses: u32,
}

impl ReservePolicy {
    const CALM: Duration = Duration::from_secs(60);
    const FAST_EVERY: Duration = Duration::from_secs(5);
    const SLOW_AFTER: Duration = Duration::from_secs(120);
    const SLOW_EVERY: Duration = Duration::from_secs(120);

    fn new(rate: u32, min: u32, now: Instant) -> Self {
        let ms = |m: f64| (m * rate as f64 / 1000.0).round() as u32;
        Self {
            min,
            max: ms(40.0).max(min),
            step: ms(2.0),
            fast: ms(1.0),
            slow: ms(0.5),
            target: min,
            calm: min,
            last_underrun: now,
            last_shrink: now,
            filling_since: None,
            near_misses: 0,
        }
    }

    fn on_underrun(&mut self, now: Instant) -> u32 {
        if now.duration_since(self.last_underrun) >= Self::CALM {
            self.calm = self.target;
        }
        self.target = (self.target + self.step).min(self.max);
        self.last_underrun = now;
        self.last_shrink = now;
        self.filling_since = None; // an underrun refills to the reserve at once
        self.target
    }

    /// Called with the buffer's lowest level of each 250 ms window; returns the new reserve when
    /// a near miss raised it.
    fn on_trough(&mut self, trough: u32, now: Instant) -> Option<u32> {
        if let Some(t) = self.filling_since {
            if trough >= self.target * 4 / 5 || now.duration_since(t) >= Duration::from_secs(8) {
                self.filling_since = None;
            } else {
                return None;
            }
        }
        if trough >= self.target / 2 || self.target >= self.max {
            return None;
        }
        if now.duration_since(self.last_underrun) >= Self::CALM {
            self.calm = self.target;
        }
        self.target = (self.target + self.step).min(self.max);
        self.last_underrun = now;
        self.last_shrink = now;
        self.filling_since = Some(now);
        self.near_misses += 1;
        Some(self.target)
    }

    /// Called a few times per second; returns the new reserve when it shrank.
    fn tick(&mut self, now: Instant) -> Option<u32> {
        let quiet = now.duration_since(self.last_underrun);
        let since = now.duration_since(self.last_shrink);
        let fast_floor = (self.calm + self.step).max(self.min);
        let new = if quiet >= Self::CALM && self.target > fast_floor && since >= Self::FAST_EVERY {
            (self.target - self.fast).max(fast_floor)
        } else if quiet >= Self::SLOW_AFTER && self.target > self.min && since >= Self::SLOW_EVERY {
            (self.target - self.slow).max(self.min)
        } else {
            return None;
        };
        self.target = new;
        self.last_shrink = now;
        Some(new)
    }
}

/// Render thread: pulls cleaned audio from its ring and feeds one output device.
fn render_thread(
    id: u32,
    kind: PortKind,
    device: Option<String>,
    shared: Arc<PortShared>,
    stop: Arc<AtomicBool>,
    port_tx: Sender<PortCmd>,
) {
    let _com = ComGuard::new();
    let _mmcss = ProAudioThread::enter();
    if let Err(e) = render_loop(id, kind, device, &shared, &stop, &port_tx) {
        log::error!("{kind:?} output failed: {e:#}");
        *shared.error.lock().unwrap() = Some(format!("{e:#}"));
        shared.failed.store(true, Ordering::Release);
    }
    shared.running.store(false, Ordering::Release);
    let _ = port_tx.send(PortCmd::Remove(id));
}

fn render_loop(
    id: u32,
    kind: PortKind,
    device: Option<String>,
    shared: &Arc<PortShared>,
    stop: &AtomicBool,
    port_tx: &Sender<PortCmd>,
) -> Result<()> {
    let mut render = Render::open(device.as_deref(), true)?;
    let rate = render.format.rate;
    let period = render.period_frames as usize;
    let ms = |m: f64| (m * rate as f64 / 1000.0).round() as u32;
    // Frames kept queued in the device buffer. The audio engine takes one period per wake-up, so
    // one period plus a small margin is enough while our thread wakes on time (it runs at
    // "Pro Audio" priority). Start at period + min(period, 3 ms); if the engine ever finds the
    // buffer (almost) empty, grow by 1 ms, up to the classic two periods.
    let max_pad = (period * 2).min(render.buffer_frames as usize);
    let mut target_pad = (period + period.min(ms(3.0) as usize)).min(max_pad);
    *shared.device_name.lock().unwrap() = render.device.name.clone();
    shared.low_latency.store(render.low_latency, Ordering::Relaxed);
    shared.period_frames.store(period as u32, Ordering::Relaxed);
    shared.rate.store(rate, Ordering::Relaxed);
    // Safety reserve (audio kept in our ring at its lowest point). The device takes whole
    // periods and we deliver 10 ms blocks; as the two clocks drift into phase, a pull can come
    // just before its block is ready, so the reserve must cover one full device period plus
    // margin: max(5 ms, period + 2 ms). Growth after underruns and recovery: see ReservePolicy.
    let min_target = ms(5.0).max(period as u32 + ms(2.0));
    let mut reserve = ReservePolicy::new(rate, min_target, Instant::now());
    shared.target_fill.store(reserve.target, Ordering::Relaxed);
    log::info!(
        "{kind:?} output '{}': {} Hz, {} ch, {:?}, period {} frames ({:.2} ms), buffer {} frames, low-latency {}",
        render.device.name, rate, render.format.channels, render.format.kind, period,
        period as f64 * 1000.0 / rate as f64, render.buffer_frames, render.low_latency
    );

    let (producer, mut consumer) = rtrb::RingBuffer::<f32>::new(rate as usize); // 1 s
    let resampler = StreamResampler::new(MODEL_RATE, rate, 480, 1.01)?;
    shared.resampler_delay.store(resampler.delay_out() as u32, Ordering::Relaxed);
    port_tx
        .send(PortCmd::Add(OutputPort {
            id,
            kind,
            producer,
            resampler,
            shared: shared.clone(),
            tmp: Vec::with_capacity(4096),
            gain: 0.0,
            last_seq: 0,
            integral: 0.0,
            rate: rate as f64,
            ring_ema: 0.0,
            last_push: None,
            win_start: Instant::now(),
            win_gap: 0.0,
            win_dsp: 0.0,
            prev_gap: 0.0,
            prev_dsp: 0.0,
        }))
        .map_err(|_| anyhow::anyhow!("engine stopped"))?;

    // Pre-fill with silence so the device starts without a glitch.
    let silence = vec![0.0f32; render.buffer_frames as usize];
    render.write_mono(&silence[..target_pad])?;
    let mut written_total = target_pad;
    render.start()?;
    shared.running.store(true, Ordering::Release);

    log::info!("{kind:?} output: keeping {:.1} ms queued in the device", target_pad as f64 * 1000.0 / rate as f64);
    let hop_frames = ms(10.0) as usize;
    let debug = std::env::var_os("VOICE_DEBUG").is_some();
    // Test switch for before/after measurements (voice-probe soak); the app never sets it.
    let near_miss = std::env::var_os("VOICE_NO_NEAR_MISS").is_none();
    let mut buf: Vec<f32> = vec![0.0; render.buffer_frames as usize];
    let mut primed = false;
    let mut started_once = false;
    let mut first_data: Option<Instant> = None;
    let mut win_min = u32::MAX;
    // Lowest ring level of the last four 250 ms windows (trim decisions need 1 s of evidence).
    let mut trough_hist: [u32; 4] = [u32::MAX; 4];
    let mut w2p_sum = 0.0f64;
    let mut win_n = 0u32;
    let mut win_start = Instant::now();
    let mut timeouts = 0;

    while !stop.load(Ordering::Acquire) {
        if !render.wait(200) {
            timeouts += 1;
            if timeouts >= 15 {
                bail!("the output device stopped responding");
            }
            continue;
        }
        timeouts = 0;
        let padding = render.padding()? as usize;
        if primed && padding < ms(0.5) as usize && target_pad < max_pad {
            target_pad = (target_pad + ms(1.0) as usize).min(max_pad);
            log::warn!("{kind:?} output: device buffer ran low; keeping {:.1} ms queued now", target_pad as f64 * 1000.0 / rate as f64);
        }
        let need = target_pad.saturating_sub(padding);
        if need == 0 {
            continue;
        }
        let target = shared.target_fill.load(Ordering::Relaxed) as usize;
        let avail = consumer.slots();
        if !primed {
            // Start once there is enough for this pull, one full 10 ms block from the
            // processing thread (it delivers in 10 ms blocks) and the safety reserve.
            // On the very first start, also wait until the microphone stream has settled
            // (its first packets often arrive in an uneven burst), then begin at exactly
            // that level by dropping the older start-up surplus.
            if avail > 0 && first_data.is_none() {
                first_data = Some(Instant::now());
            }
            let want = target + need + hop_frames;
            let settled = started_once || first_data.is_some_and(|t| t.elapsed() >= Duration::from_millis(80));
            if settled && avail >= want {
                if !started_once && avail > want {
                    if let Ok(c) = consumer.read_chunk(avail - want) {
                        c.commit_all();
                    }
                }
                primed = true;
                started_once = true;
            } else {
                render.write_mono(&silence[..need])?;
                written_total += need;
                continue;
            }
        }
        let avail = consumer.slots();
        let out = &mut buf[..need];
        let take = need.min(avail);
        if let Ok(chunk) = consumer.read_chunk(take) {
            let (a, b) = chunk.as_slices();
            out[..a.len()].copy_from_slice(a);
            out[a.len()..a.len() + b.len()].copy_from_slice(b);
            chunk.commit_all();
        }
        if take < need {
            out[take..].fill(0.0);
            primed = false;
            trough_hist = [u32::MAX; 4];
            shared.underruns.fetch_add(1, Ordering::Relaxed);
            let t = reserve.on_underrun(Instant::now());
            shared.target_fill.store(t, Ordering::Relaxed);
            log::warn!(
                "{kind:?} output underrun; safety reserve now {:.1} ms (last 1-2 s: longest gap between processed blocks {:.1} ms, slowest AI step {:.1} ms)",
                t as f64 * 1000.0 / rate as f64,
                shared.gap_ms_recent.load(),
                shared.dsp_ms_recent.load()
            );
        }
        render.write_mono(out)?;
        written_total += out.len();

        // Latency guard: if something stalled and a big backlog built up, drop it in one go
        // rather than carrying extra delay for minutes.
        let fill = consumer.slots();
        if primed && fill > target + 480 + ms(60.0) as usize {
            let drop_n = fill - (target + 480);
            if let Ok(c) = consumer.read_chunk(drop_n) {
                c.commit_all();
            }
            log::warn!("{kind:?} output: dropped {drop_n} frames of backlog");
        }

        let fill = consumer.slots() as u32;
        win_min = win_min.min(fill);
        if let Ok((pos, _)) = render.clock_position() {
            w2p_sum += written_total as f64 - pos;
        }
        win_n += 1;
        if win_start.elapsed() >= Duration::from_millis(250) {
            if primed {
                if let Some(t) = near_miss.then(|| reserve.on_trough(win_min, Instant::now())).flatten() {
                    shared.target_fill.store(t, Ordering::Relaxed);
                    log::info!(
                        "{kind:?} output: near miss (buffer fell to {:.1} ms), safety reserve now {:.1} ms (last 1-2 s: longest gap {:.1} ms, slowest AI step {:.1} ms)",
                        win_min as f64 * 1000.0 / rate as f64,
                        t as f64 * 1000.0 / rate as f64,
                        shared.gap_ms_recent.load(),
                        shared.dsp_ms_recent.load()
                    );
                }
                let mut trough = win_min;
                trough_hist.rotate_left(1);
                trough_hist[3] = win_min;
                // Only with a full second of settled history (no gaps after start/underrun).
                let low_1s = if trough_hist.contains(&u32::MAX) { u32::MAX } else { *trough_hist.iter().min().unwrap() };
                // More buffered than needed for a whole second (typical right after start-up):
                // drop the extra in one go, but only if those samples are silent, so nothing
                // audible is lost. Clean Mic output is truly silent between words, so this
                // happens quickly. Keep 3 ms above the reserve, for scheduling jitter.
                let excess = if low_1s == u32::MAX { 0 } else { low_1s.saturating_sub(target as u32 + ms(3.0)) };
                if excess > ms(1.5) {
                    if let Ok(chunk) = consumer.read_chunk(excess as usize) {
                        let (a, b) = chunk.as_slices();
                        if a.iter().chain(b).all(|x| x.abs() < 0.003) {
                            chunk.commit_all();
                            trough = trough.saturating_sub(excess);
                            trough_hist = [u32::MAX; 4];
                            if debug {
                                log::info!("{kind:?}: trimmed {:.1} ms of silent backlog", excess as f64 * 1000.0 / rate as f64);
                            }
                        }
                    }
                }
                if debug {
                    log::info!(
                        "{kind:?}: ring wait {:.2} ms, write->play {:.2} ms, trough {:.2} ms, reserve {:.2} ms, device queue {:.2} ms, drift corr {:+.0} ppm, underruns {}",
                        shared.ring_ms.load(),
                        w2p_sum / win_n as f64 * 1000.0 / rate as f64,
                        trough as f64 * 1000.0 / rate as f64,
                        target as f64 * 1000.0 / rate as f64,
                        target_pad as f64 * 1000.0 / rate as f64,
                        shared.ratio_ppm.load(),
                        shared.underruns.load(Ordering::Relaxed)
                    );
                }
                shared.min_fill.store(trough, Ordering::Relaxed);
                shared.write_to_play_ms.store((w2p_sum / win_n as f64 * 1000.0 / rate as f64) as f32);
                shared.stat_seq.fetch_add(1, Ordering::Release);
            }
            win_min = u32::MAX;
            w2p_sum = 0.0;
            win_n = 0;
            win_start = Instant::now();
            if let Some(t) = reserve.tick(Instant::now()) {
                shared.target_fill.store(t, Ordering::Relaxed);
                if debug {
                    log::info!("{kind:?}: safety reserve now {:.1} ms", t as f64 * 1000.0 / rate as f64);
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Capture + processing

#[derive(Default)]
struct CaptureShared {
    failed: AtomicBool,
    error: Mutex<Option<String>>,
    running: AtomicBool,
    device_id: Mutex<String>,
    device_name: Mutex<String>,
    rate: AtomicU32,
    channels: AtomicU32,
    /// Model delay + input resampler (ms).
    fixed_latency_ms: AtomicF32,
    /// Measured: how old a microphone packet is when we receive it (ms, smoothed).
    capture_age_ms: AtomicF32,
}

/// Picks how to turn a multi-channel mic into mono. Most USB mics/headsets deliver the same
/// signal on both channels (average them); some only use the left channel (then averaging would
/// cost 6 dB, so use the live channel alone).
struct Downmix {
    energy: Vec<f32>,
    single: Option<usize>,
}

impl Downmix {
    fn new(ch: usize) -> Self {
        Self { energy: vec![0.0; ch], single: None }
    }

    fn process(&mut self, inter: &[f32], ch: usize, out: &mut Vec<f32>) {
        if ch == 1 {
            out.extend_from_slice(inter);
            return;
        }
        let frames = inter.len() / ch;
        if frames == 0 {
            return;
        }
        let a = (frames as f32 / 96_000.0).min(1.0); // ~2 s time constant
        for c in 0..ch {
            let e: f32 = inter.iter().skip(c).step_by(ch).map(|x| x * x).sum::<f32>() / frames as f32;
            self.energy[c] += a * (e - self.energy[c]);
        }
        let (loud, max) = self
            .energy
            .iter()
            .enumerate()
            .fold((0, 0.0f32), |acc, (i, &e)| if e > acc.1 { (i, e) } else { acc });
        let others_max = self.energy.iter().enumerate().filter(|(i, _)| *i != loud).fold(0.0f32, |m, (_, &e)| m.max(e));
        if max > 1e-9 {
            match self.single {
                None if others_max < max * 0.0025 => self.single = Some(loud), // others < -26 dB
                Some(_) if others_max > max * 0.04 => self.single = None,      // others > -14 dB
                _ => {}
            }
        }
        match self.single {
            Some(c) => out.extend(inter.iter().skip(c).step_by(ch).copied()),
            None => {
                let k = 1.0 / ch as f32;
                out.extend(inter.chunks_exact(ch).map(|f| f.iter().sum::<f32>() * k));
            }
        }
    }
}

fn capture_thread(
    input: Option<String>,
    model: Model,
    controls: Arc<Controls>,
    meters: Arc<Meters>,
    shared: Arc<CaptureShared>,
    stop: Arc<AtomicBool>,
    port_rx: Receiver<PortCmd>,
) {
    let _com = ComGuard::new();
    let _mmcss = ProAudioThread::enter();
    if let Err(e) = capture_loop(input, model, &controls, &meters, &shared, &stop, port_rx) {
        log::error!("microphone/processing failed: {e:#}");
        *shared.error.lock().unwrap() = Some(format!("{e:#}"));
        shared.failed.store(true, Ordering::Release);
    }
    shared.running.store(false, Ordering::Release);
}

fn capture_loop(
    input: Option<String>,
    model: Model,
    controls: &Controls,
    meters: &Meters,
    shared: &CaptureShared,
    stop: &AtomicBool,
    port_rx: Receiver<PortCmd>,
) -> Result<()> {
    // Post-filter OFF: the blind 320-mix benchmark showed it lowers PESQ (2.73 -> 2.54) and the
    // speaker voiceprint match (0.877 -> 0.858) in exchange for ~2.6 dB quieter pauses. Keeping
    // the voice intact wins (see test-audio/benchmark_results.md).
    // keeps the most voice; the post-filter only adds suppression where we already have plenty.
    let mut denoiser = Denoiser::new(model, 0.0)?;
    let hop = denoiser.hop_size();
    let dfn_delay = denoiser.delay_samples();
    {
        // The first inferences allocate and are several times slower than normal; get them out
        // of the way on inaudible noise (-80 dBFS) before real audio flows.
        let (mut a, mut b) = (vec![0.0f32; hop], vec![0.0f32; hop]);
        let mut seed = 0x1234_5678u32;
        let t = Instant::now();
        for _ in 0..30 {
            for v in a.iter_mut() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2e-4;
            }
            denoiser.process(&a, &mut b);
        }
        log::info!("model warm-up: 30 frames in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    }

    let mut cap = Capture::open(input.as_deref(), false, true)?;
    let rate = cap.format.rate;
    let ch = cap.format.channels;
    *shared.device_id.lock().unwrap() = cap.device.id.clone();
    *shared.device_name.lock().unwrap() = cap.device.name.clone();
    shared.rate.store(rate, Ordering::Relaxed);
    shared.channels.store(ch as u32, Ordering::Relaxed);
    log::info!(
        "microphone '{}': {} Hz, {} ch, {:?}, period {} frames, buffer {} frames, model {:?}",
        cap.device.name, rate, ch, cap.format.kind, cap.period_frames, cap.buffer_frames, model
    );

    let mut in_rs = if rate != MODEL_RATE {
        Some(StreamResampler::new(rate, MODEL_RATE, (rate / 1000) as usize, 1.0001)?)
    } else {
        None
    };
    let in_rs_ms = in_rs.as_ref().map_or(0.0, |r| r.delay_out() as f32 / 48.0);
    shared.fixed_latency_ms.store(dfn_delay as f32 / 48.0 + in_rs_ms);

    // No rumble high-pass: the blind benchmark showed the 35 Hz filter changes nothing audible
    // (PESQ 2.80 either way, same voiceprint) but shifts the phase of the lowest frequencies
    // (SI-SDR 17.8 -> 12.5). DeepFilterNet removes rumble itself.
    let mut dry = DelayLine::new(dfn_delay);
    let mut limiter = Limiter::new(MODEL_RATE as f32);
    // Enhance runs all the time (cheap) so its levels are settled when switched on; the switch
    // cross-fades over 30 ms.
    let mut enhancer = crate::enhance::Enhancer::new(MODEL_RATE as f32);
    enhancer.set_level_gain_db(controls.enhance_gain_db.load());
    let mut enh_buf = vec![0.0f32; hop];
    let mut enh_mix = if controls.enhance.load(Ordering::Relaxed) { 1.0f32 } else { 0.0 };
    let mut downmix = Downmix::new(ch);
    let mut ports: Vec<OutputPort> = Vec::new();
    let mut mic_tap: Option<rtrb::Producer<f32>> = None;
    let mut tts_play: Option<rtrb::Consumer<f32>> = None;
    let mut rec_tap: Option<rtrb::Producer<f32>> = None;
    let mut tts_buf = vec![0.0f32; hop];
    let mut main_out = vec![0.0f32; hop];
    let mut mon_out = vec![0.0f32; hop];
    let mut main_limiter = Limiter::new(MODEL_RATE as f32);
    // Smooth 15 ms ramp for muting raw mic / monitor gate or cross-fading translated audio (prevents clicks & underruns).
    let mut raw_gate_gain = 1.0f32;
    let mut monitor_gate_gain = 1.0f32;
    let gate_step = 1.0 / (0.015 * MODEL_RATE as f32);

    let mut inter: Vec<f32> = Vec::with_capacity(rate as usize * ch);
    let mut mono: Vec<f32> = Vec::with_capacity(rate as usize);
    let mut pending: Vec<f32> = Vec::with_capacity(MODEL_RATE as usize);
    let mut x = vec![0.0f32; hop];
    let mut enh = vec![0.0f32; hop];
    let mut dry_out = vec![0.0f32; hop];
    let mut out = vec![0.0f32; hop];
    // 0 = dry, 1 = cleaned. Ramps over 30 ms so toggling Clean Mic never clicks.
    let mut mix = if controls.clean_enabled.load(Ordering::Relaxed) { 1.0f32 } else { 0.0 };
    let mix_step = 1.0 / (0.030 * MODEL_RATE as f32);
    let mut atten = strength_to_atten_db(controls.strength.load());
    denoiser.set_atten_db(atten);
    let (mut dsp_sum, mut dsp_max, mut dsp_n) = (0.0f64, 0.0f64, 0u32);

    cap.start()?;
    shared.running.store(true, Ordering::Release);
    let mut silent_ms = 0u32;
    let debug = std::env::var_os("VOICE_DEBUG").is_some();
    let (mut age_sum, mut age_max, mut age_n) = (0.0f64, 0.0f64, 0u32);
    let mut age_ema = 0.0f64;

    while !stop.load(Ordering::Acquire) {
        // Port add/remove & translator hook requests from the supervisor / render threads.
        while let Ok(cmd) = port_rx.try_recv() {
            match cmd {
                PortCmd::Add(p) => {
                    ports.retain(|q| q.id != p.id);
                    ports.push(p)
                }
                PortCmd::Remove(id) => ports.retain(|p| p.id != id),
                PortCmd::TranslatorHook(h) => match h {
                    TranslatorHookCmd::SetMicTap(p) => mic_tap = p,
                    TranslatorHookCmd::SetTtsPlay(c) => tts_play = c,
                    TranslatorHookCmd::SetRecTap(p) => rec_tap = p,
                },
            }
        }
        ports.retain(|p| !p.producer.is_abandoned());
        if mic_tap.as_ref().is_some_and(|p| p.is_abandoned()) {
            mic_tap = None;
        }
        if tts_play.as_ref().is_some_and(|c| c.is_abandoned()) {
            tts_play = None;
        }
        if rec_tap.as_ref().is_some_and(|p| p.is_abandoned()) {
            rec_tap = None;
        }

        if !cap.wait(100) {
            silent_ms += 100;
            if silent_ms >= 3000 {
                bail!("the microphone stopped delivering audio (unplugged or in use exclusively?)");
            }
            continue;
        }
        silent_ms = 0;
        inter.clear();
        let info = cap.read(&mut inter)?;
        if info.discontinuity {
            log::debug!("capture discontinuity");
        }
        if let Some(q) = info.first_qpc {
            let age = (audio::qpc_now_hns() as f64 - q as f64) / 1e4;
            if (0.0..1000.0).contains(&age) {
                age_ema = if age_ema == 0.0 { age } else { age_ema + 0.05 * (age - age_ema) };
                shared.capture_age_ms.store(age_ema as f32);
            }
        }
        if let (true, Some(q)) = (debug, info.first_qpc) {
            let age = (audio::qpc_now_hns() as f64 - q as f64) / 1e4;
            age_sum += age;
            age_max = age_max.max(age);
            age_n += 1;
            if age_n == 100 {
                log::info!("capture: packet age when read avg {:.2} ms max {:.2} ms, frames/read {}", age_sum / 100.0, age_max, info.frames);
                (age_sum, age_max, age_n) = (0.0, 0.0, 0);
            }
        }
        if info.frames == 0 {
            continue;
        }
        mono.clear();
        downmix.process(&inter, ch, &mut mono);
        match in_rs.as_mut() {
            Some(r) => r.process(&mono, &mut pending),
            None => pending.extend_from_slice(&mono),
        }

        // Bound catch-up backlog after a transient OS/GPU stall to 80 ms so the real-time DSP
        // loop stays crisp instead of spinning through stale audio.
        let max_backlog = hop * 8;
        if pending.len() > max_backlog {
            let excess = pending.len() - max_backlog;
            pending.drain(..excess);
        }

        let mut pos = 0;
        while pending.len() - pos >= hop {
            x.copy_from_slice(&pending[pos..pos + hop]);
            pos += hop;
            // Scrub any non-finite driver sample before it can poison IIR/DFN state permanently.
            for v in &mut x {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            meters.input_peak.fetch_max(peak(&x));

            // Strength changes glide (max 6 dB per 10 ms) so dragging the slider is smooth.
            let want = strength_to_atten_db(controls.strength.load());
            atten += (want - atten).clamp(-6.0, 6.0);
            denoiser.set_atten_db(atten);

            let t = Instant::now();
            denoiser.process(&x, &mut enh);
            let dt = t.elapsed().as_secs_f64() * 1e3;
            dsp_sum += dt;
            dsp_max = dsp_max.max(dt);
            dsp_n += 1;
            meters.dsp_ms_peak.fetch_max(dt as f32);

            dry.process(&x, &mut dry_out);
            let target = if controls.clean_enabled.load(Ordering::Relaxed) { 1.0 } else { 0.0 };
            if mix == target {
                if mix == 1.0 {
                    out.copy_from_slice(&enh);
                } else {
                    out.copy_from_slice(&dry_out);
                }
            } else {
                for i in 0..hop {
                    mix = if target > mix { (mix + mix_step).min(1.0) } else { (mix - mix_step).max(0.0) };
                    out[i] = mix * enh[i] + (1.0 - mix) * dry_out[i];
                }
            }
            enh_buf.copy_from_slice(&out);
            enhancer.process(&mut enh_buf, denoiser.last_lsnr());
            controls.enhance_gain_db.store(enhancer.level_gain_db());
            let et = if controls.enhance.load(Ordering::Relaxed) { 1.0 } else { 0.0 };
            if enh_mix == et {
                if et == 1.0 {
                    out.copy_from_slice(&enh_buf);
                }
            } else {
                for i in 0..hop {
                    enh_mix = if et > enh_mix { (enh_mix + mix_step).min(1.0) } else { (enh_mix - mix_step).max(0.0) };
                    out[i] = enh_mix * enh_buf[i] + (1.0 - enh_mix) * out[i];
                }
            }
            limiter.process(&mut out);
            meters.output_peak.fetch_max(peak(&out));
            meters.frames.fetch_add(1, Ordering::Relaxed);

            // Non-blocking clean voice tap for Voice Profile recorder.
            if controls.recording_voice_ref.load(Ordering::Relaxed) {
                if let Some(prod) = rec_tap.as_mut() {
                    let n = hop.min(prod.slots());
                    if n > 0 {
                        if let Ok(chunk) = prod.write_chunk_uninit(n) {
                            chunk.fill_from_iter(out[..n].iter().copied());
                        }
                    }
                }
            }

            let tr_on = controls.translate_outgoing.load(Ordering::Relaxed);
            if tr_on {
                // Tap cleaned 48 kHz speech to the translator bridge (never blocks Pro Audio).
                if let Some(prod) = mic_tap.as_mut() {
                    let n = hop.min(prod.slots());
                    if n > 0 {
                        if let Ok(chunk) = prod.write_chunk_uninit(n) {
                            chunk.fill_from_iter(out[..n].iter().copied());
                        }
                    }
                }

                // Pull cloned translated 48 kHz speech from the GPU worker if available.
                tts_buf.fill(0.0);
                let mut tts_got = 0usize;
                if let Some(cons) = tts_play.as_mut() {
                    let avail = cons.slots();
                    let take = hop.min(avail);
                    if take > 0 {
                        if let Ok(chunk) = cons.read_chunk(take) {
                            let (a, b) = chunk.as_slices();
                            tts_buf[..a.len()].copy_from_slice(a);
                            tts_buf[a.len()..a.len() + b.len()].copy_from_slice(b);
                            chunk.commit_all();
                            tts_got = take;
                        }
                    }
                }
                let t_pk = if tts_got > 0 { peak(&tts_buf) } else { 0.0 };
                meters.translated_peak.fetch_max(t_pk);

                let mute_raw = controls.translate_mute_raw.load(Ordering::Relaxed);
                let target_raw_gain = if mute_raw {
                    0.0
                } else if t_pk > 0.004 {
                    0.18 // soft duck raw voice while translated speech plays
                } else {
                    1.0
                };
                for i in 0..hop {
                    if raw_gate_gain < target_raw_gain {
                        raw_gate_gain = (raw_gate_gain + gate_step).min(target_raw_gain);
                    } else if raw_gate_gain > target_raw_gain {
                        raw_gate_gain = (raw_gate_gain - gate_step).max(target_raw_gain);
                    }
                    main_out[i] = out[i] * raw_gate_gain + tts_buf[i];
                }
                main_limiter.process(&mut main_out);

                let target_mon_gain = if mute_raw { 0.0 } else { 1.0 };
                for i in 0..hop {
                    if monitor_gate_gain < target_mon_gain {
                        monitor_gate_gain = (monitor_gate_gain + gate_step).min(target_mon_gain);
                    } else if monitor_gate_gain > target_mon_gain {
                        monitor_gate_gain = (monitor_gate_gain - gate_step).max(target_mon_gain);
                    }
                    mon_out[i] = out[i] * monitor_gate_gain;
                }

                for p in ports.iter_mut() {
                    match p.kind {
                        PortKind::Main => p.push(&main_out, controls, dt as f32),
                        // Always push every hop to Monitor (ramped to silence when mute_raw is on)
                        // so the Monitor ring buffer NEVER starves/underruns or spikes reserve!
                        PortKind::Monitor => p.push(&mon_out, controls, dt as f32),
                    }
                }
            } else {
                // Drain any stale TTS samples while outgoing translation is off so toggling back ON
                // never replays buffered speech from an earlier session.
                if let Some(cons) = tts_play.as_mut() {
                    let avail = cons.slots();
                    if avail > 0 {
                        if let Ok(chunk) = cons.read_chunk(avail) {
                            chunk.commit_all();
                        }
                    }
                }
                // Smoothly restore gate gains to 1.0 when Live Translation is off (zero extra cost).
                raw_gate_gain = 1.0;
                monitor_gate_gain = 1.0;
                for p in ports.iter_mut() {
                    p.push(&out, controls, dt as f32);
                }
            }
        }
        pending.drain(..pos);

        if dsp_n >= 100 {
            meters.dsp_ms_avg.store((dsp_sum / dsp_n as f64) as f32);
            meters.dsp_ms_max.store(dsp_max as f32);
            dsp_sum = 0.0;
            dsp_max = 0.0;
            dsp_n = 0;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Pipeline (one capture thread + up to two outputs) and the supervisor that keeps it alive.

#[allow(dead_code)]
struct PortHandle {
    kind: PortKind,
    device: Option<String>,
    shared: Arc<PortShared>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    id: u32,
}

impl PortHandle {
    fn stop(mut self, port_tx: &Sender<PortCmd>) {
        self.stop.store(true, Ordering::Release);
        let _ = port_tx.send(PortCmd::Remove(self.id));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Pipeline {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<CaptureShared>,
    port_tx: Sender<PortCmd>,
    main: Option<PortHandle>,
    monitor: Option<PortHandle>,
    retry_main: Option<Instant>,
    retry_monitor: Option<Instant>,
    next_id: u32,
}

impl Pipeline {
    fn start(cfg: &EngineConfig, controls: &Arc<Controls>, meters: &Arc<Meters>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(CaptureShared::default());
        let (port_tx, port_rx) = mpsc::channel();
        let thread = {
            let (input, model, controls, meters, shared, stop) =
                (cfg.input.clone(), cfg.model, controls.clone(), meters.clone(), shared.clone(), stop.clone());
            std::thread::Builder::new()
                .name("voice-capture".into())
                .spawn(move || capture_thread(input, model, controls, meters, shared, stop, port_rx))
                .expect("spawn capture thread")
        };
        let mut p = Pipeline {
            stop,
            thread: Some(thread),
            shared,
            port_tx,
            main: None,
            monitor: None,
            retry_main: None,
            retry_monitor: None,
            next_id: 1,
        };
        p.set_ports(cfg);
        p
    }

    fn spawn_port(&mut self, kind: PortKind, device: Option<String>) -> PortHandle {
        let id = self.next_id;
        self.next_id += 1;
        let shared = Arc::new(PortShared::default());
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (device, shared, stop, tx) = (device.clone(), shared.clone(), stop.clone(), self.port_tx.clone());
            std::thread::Builder::new()
                .name(format!("voice-{kind:?}").to_lowercase())
                .spawn(move || render_thread(id, kind, device, shared, stop, tx))
                .expect("spawn render thread")
        };
        PortHandle { kind, device, shared, stop, thread: Some(thread), id }
    }

    /// Brings the outputs in line with `cfg` without touching the microphone stream.
    fn set_ports(&mut self, cfg: &EngineConfig) {
        // Main output: Some(Some(id)) when wanted, None when no output is selected.
        let want_main = cfg.output.clone().map(Some);
        let have_main = self.main.as_ref().map(|p| p.device.clone());
        if want_main != have_main {
            if let Some(p) = self.main.take() {
                p.stop(&self.port_tx);
            }
            self.retry_main = None;
            if let Some(dev) = want_main {
                self.main = Some(self.spawn_port(PortKind::Main, dev));
            }
        }
        // Monitor: Some(None) = enabled on the Windows default output.
        let want_mon = cfg.monitor_enabled.then(|| cfg.monitor.clone());
        let have_mon = self.monitor.as_ref().map(|p| p.device.clone());
        if want_mon != have_mon {
            self.restart_monitor(want_mon);
        }
    }

    fn restart_monitor(&mut self, dev: Option<Option<String>>) {
        if let Some(p) = self.monitor.take() {
            p.stop(&self.port_tx);
        }
        self.retry_monitor = None;
        if let Some(dev) = dev {
            self.monitor = Some(self.spawn_port(PortKind::Monitor, dev));
        }
    }

    /// Restarts an output whose device failed (e.g. unplugged headphones), after 2 s.
    fn heal_ports(&mut self) {
        let now = Instant::now();
        for kind in [PortKind::Main, PortKind::Monitor] {
            let (failed, retry) = match kind {
                PortKind::Main => (self.main.as_ref(), &mut self.retry_main),
                PortKind::Monitor => (self.monitor.as_ref(), &mut self.retry_monitor),
            };
            let failed = failed.is_some_and(|p| p.shared.failed.load(Ordering::Acquire));
            if !failed {
                *retry = None;
                continue;
            }
            match *retry {
                None => *retry = Some(now + Duration::from_secs(2)),
                Some(t) if now >= t => {
                    let slot = match kind {
                        PortKind::Main => &mut self.main,
                        PortKind::Monitor => &mut self.monitor,
                    };
                    let old = slot.take().unwrap();
                    let dev = old.device.clone();
                    old.stop(&self.port_tx);
                    let h = self.spawn_port(kind, dev);
                    match kind {
                        PortKind::Main => {
                            self.main = Some(h);
                            self.retry_main = None;
                        }
                        PortKind::Monitor => {
                            self.monitor = Some(h);
                            self.retry_monitor = None;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn port_status(&self, p: &PortHandle) -> PortStatus {
        let s = &p.shared;
        let rate = s.rate.load(Ordering::Relaxed).max(1) as f32;
        let rs_ms = s.resampler_delay.load(Ordering::Relaxed) as f32 * 1000.0 / rate;
        let running = s.running.load(Ordering::Acquire);
        PortStatus {
            device: s.device_name.lock().unwrap().clone(),
            running,
            error: s.error.lock().unwrap().clone(),
            latency_ms: if running {
                self.shared.capture_age_ms.load()
                    + self.shared.fixed_latency_ms.load()
                    + rs_ms
                    + s.ring_ms.load()
                    + s.write_to_play_ms.load()
            } else {
                0.0
            },
            underruns: s.underruns.load(Ordering::Relaxed),
            low_latency: s.low_latency.load(Ordering::Relaxed),
            period_ms: s.period_frames.load(Ordering::Relaxed) as f32 * 1000.0 / rate,
            drift_ppm: s.ratio_ppm.load(),
        }
    }

    fn status(&self) -> Status {
        Status {
            running: self.shared.running.load(Ordering::Acquire),
            starting: !self.shared.running.load(Ordering::Acquire) && !self.shared.failed.load(Ordering::Acquire),
            error: self.shared.error.lock().unwrap().clone(),
            input_device: self.shared.device_name.lock().unwrap().clone(),
            input_rate: self.shared.rate.load(Ordering::Relaxed),
            input_channels: self.shared.channels.load(Ordering::Relaxed) as usize,
            output: self.main.as_ref().map(|p| self.port_status(p)),
            monitor: self.monitor.as_ref().map(|p| self.port_status(p)),
        }
    }

    fn shutdown(mut self) {
        if let Some(p) = self.main.take() {
            p.stop(&self.port_tx);
        }
        if let Some(p) = self.monitor.take() {
            p.stop(&self.port_tx);
        }
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

enum Cmd {
    Configure(EngineConfig),
    TranslatorHook(TranslatorHookCmd),
    Shutdown,
}

/// Handle owned by the UI. Cheap to query; all heavy work happens on the engine threads.
pub struct EngineHandle {
    pub controls: Arc<Controls>,
    pub meters: Arc<Meters>,
    status: Arc<Mutex<Status>>,
    tx: Mutex<Sender<Cmd>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl EngineHandle {
    pub fn start(cfg: EngineConfig, controls: Arc<Controls>) -> Self {
        let meters = Arc::new(Meters::default());
        let status = Arc::new(Mutex::new(Status { starting: true, ..Default::default() }));
        let (tx, rx) = mpsc::channel();
        let thread = {
            let (controls, meters, status) = (controls.clone(), meters.clone(), status.clone());
            std::thread::Builder::new()
                .name("voice-supervisor".into())
                .spawn(move || supervisor(cfg, controls, meters, status, rx))
                .expect("spawn supervisor")
        };
        Self { controls, meters, status, tx: Mutex::new(tx), thread: Mutex::new(Some(thread)) }
    }

    pub fn configure(&self, cfg: EngineConfig) {
        let _ = self.tx.lock().unwrap().send(Cmd::Configure(cfg));
    }

    pub fn send_translator_hook(&self, hook: TranslatorHookCmd) {
        let _ = self.tx.lock().unwrap().send(Cmd::TranslatorHook(hook));
    }

    pub fn clone_hook_sender(&self) -> Arc<dyn Fn(TranslatorHookCmd) + Send + Sync> {
        let tx = self.tx.lock().unwrap().clone();
        Arc::new(move |h| {
            let _ = tx.send(Cmd::TranslatorHook(h));
        })
    }

    pub fn status(&self) -> Status {
        self.status.lock().unwrap().clone()
    }

    /// Stops all audio threads and waits for them (idempotent).
    pub fn shutdown(&self) {
        let _ = self.tx.lock().unwrap().send(Cmd::Shutdown);
        if let Some(t) = self.thread.lock().unwrap().take() {
            let _ = t.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Controls {
    pub fn new(clean: bool, strength: f32, monitor_volume_pct: f32) -> Self {
        Self {
            clean_enabled: AtomicBool::new(clean),
            enhance: AtomicBool::new(false),
            enhance_gain_db: AtomicF32::new(0.0),
            strength: AtomicF32::new(strength),
            monitor_volume: AtomicF32::new(monitor_volume_pct / 100.0),
            translate_outgoing: AtomicBool::new(false),
            translate_mute_raw: AtomicBool::new(true),
            recording_voice_ref: AtomicBool::new(false),
        }
    }
}

fn supervisor(
    mut cfg: EngineConfig,
    controls: Arc<Controls>,
    meters: Arc<Meters>,
    status: Arc<Mutex<Status>>,
    rx: Receiver<Cmd>,
) {
    let _com = ComGuard::new();
    let mut pipe: Option<Pipeline> = None;
    let mut next_try = Instant::now();
    let mut backoff = Duration::from_millis(500);
    let mut last_error: Option<String> = None;
    let default_id = |d: Dir| audio::default_device(d).ok().flatten().map(|d| d.id);
    // Windows default devices as they were when the current streams were opened.
    let mut default_in: Option<String> = None;
    let mut default_out: Option<String> = default_id(Dir::Render);
    let mut last_default_check = Instant::now();
    let mut last_report = Instant::now();
    let mut report_every = Duration::from_secs(5);
    // Queue translator ring-buffer hooks that arrive while `pipe` is starting/restarting
    // so they are never silently dropped on startup races.
    let mut pending_mic_tap: Option<Option<rtrb::Producer<f32>>> = None;
    let mut pending_tts_play: Option<Option<rtrb::Consumer<f32>>> = None;
    let mut pending_rec_tap: Option<Option<rtrb::Producer<f32>>> = None;

    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(Cmd::Configure(new)) => {
                let restart = new.input != cfg.input || new.model != cfg.model;
                if restart {
                    if let Some(p) = pipe.take() {
                        p.shutdown();
                    }
                    next_try = Instant::now();
                    backoff = Duration::from_millis(500);
                } else if let Some(p) = pipe.as_mut() {
                    p.set_ports(&new);
                }
                cfg = new;
            }
            Ok(Cmd::TranslatorHook(hook)) => {
                if let Some(p) = pipe.as_ref() {
                    let _ = p.port_tx.send(PortCmd::TranslatorHook(hook));
                } else {
                    match hook {
                        TranslatorHookCmd::SetMicTap(v) => pending_mic_tap = Some(v),
                        TranslatorHookCmd::SetTtsPlay(v) => pending_tts_play = Some(v),
                        TranslatorHookCmd::SetRecTap(v) => pending_rec_tap = Some(v),
                    }
                }
            }
            Ok(Cmd::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }

        // Microphone/processing failure -> restart everything after a back-off.
        if pipe.as_ref().is_some_and(|p| p.shared.failed.load(Ordering::Acquire)) {
            let p = pipe.take().unwrap();
            last_error = p.shared.error.lock().unwrap().clone();
            p.shutdown();
            next_try = Instant::now() + backoff;
            backoff = (backoff * 2).min(Duration::from_secs(5));
        }
        if pipe.is_none() && Instant::now() >= next_try {
            default_in = default_id(Dir::Capture);
            let started = Pipeline::start(&cfg, &controls, &meters);
            if let Some(v) = pending_mic_tap.take() {
                let _ = started
                    .port_tx
                    .send(PortCmd::TranslatorHook(TranslatorHookCmd::SetMicTap(v)));
            }
            if let Some(v) = pending_tts_play.take() {
                let _ = started
                    .port_tx
                    .send(PortCmd::TranslatorHook(TranslatorHookCmd::SetTtsPlay(v)));
            }
            if let Some(v) = pending_rec_tap.take() {
                let _ = started
                    .port_tx
                    .send(PortCmd::TranslatorHook(TranslatorHookCmd::SetRecTap(v)));
            }
            pipe = Some(started);
        }
        if let Some(p) = pipe.as_mut() {
            if p.shared.running.load(Ordering::Acquire) {
                backoff = Duration::from_millis(500);
                last_error = None;
            }
            p.heal_ports();
        }

        // Follow the Windows default devices when the user picked "Default".
        if last_default_check.elapsed() >= Duration::from_secs(2) {
            last_default_check = Instant::now();
            if cfg.input.is_none() && pipe.is_some() {
                let now = default_id(Dir::Capture);
                if now.is_some() && now != default_in {
                    log::info!("Windows default microphone changed; reopening");
                    pipe.take().unwrap().shutdown();
                    next_try = Instant::now();
                }
            }
            let now = default_id(Dir::Render);
            if now.is_some() && now != default_out {
                default_out = now;
                if cfg.monitor_enabled && cfg.monitor.is_none() {
                    if let Some(p) = pipe.as_mut() {
                        log::info!("Windows default output changed; moving 'Hear myself'");
                        p.restart_monitor(Some(None));
                    }
                }
            }
        }

        let mut st = match pipe.as_ref() {
            Some(p) => p.status(),
            None => Status::default(),
        };
        if st.error.is_none() {
            st.error = last_error.clone();
        }
        if pipe.is_none() {
            st.starting = false;
        }
        // Latency/health line in voice.log: 5 s after (re)start, then every 5 minutes.
        if st.running && last_report.elapsed() >= report_every {
            last_report = Instant::now();
            report_every = Duration::from_secs(300);
            let m = &meters;
            let fmt = |p: &Option<PortStatus>| {
                p.as_ref().filter(|p| p.running).map_or("off".to_string(), |p| {
                    format!("{} ~{:.0} ms (underruns {}, drift {:+.0} ppm)", p.device, p.latency_ms, p.underruns, p.drift_ppm)
                })
            };
            log::info!(
                "status: mic '{}' | output {} | hear-myself {} | model {:.2} ms/10 ms (slowest since last report {:.2})",
                st.input_device, fmt(&st.output), fmt(&st.monitor), m.dsp_ms_avg.load(), m.dsp_ms_peak.swap(0.0)
            );
        }
        if !st.running {
            last_report = Instant::now();
            report_every = Duration::from_secs(5);
        }
        *status.lock().unwrap() = st;
    }
    if let Some(p) = pipe.take() {
        p.shutdown();
    }
}


#[cfg(test)]
mod tests {
    use super::ReservePolicy;
    use std::time::{Duration, Instant};

    const RATE: u32 = 48_000;
    fn ms(f: u32) -> f64 {
        f as f64 * 1000.0 / RATE as f64
    }

    /// Runs the policy's 250 ms tick from `from` to `to` (seconds after `t0`).
    fn run(p: &mut ReservePolicy, t0: Instant, from: f64, to: f64) {
        let mut t = from;
        while t < to {
            p.tick(t0 + Duration::from_secs_f64(t));
            t += 0.25;
        }
    }

    #[test]
    fn one_off_stall_is_forgotten_in_minutes() {
        // Main output to VB-CABLE: 2.67 ms period -> minimum reserve 5 ms (240 frames).
        let t0 = Instant::now();
        let mut p = ReservePolicy::new(RATE, 240, t0);
        run(&mut p, t0, 0.0, 600.0); // ten calm minutes
        // The 2026-11-22 14:45 incident: ~18 underruns spread over 14 s.
        for i in 0..18 {
            p.on_underrun(t0 + Duration::from_secs_f64(600.0 + i as f64 * 0.8));
        }
        assert_eq!(ms(p.target), 40.0);
        run(&mut p, t0, 614.0, 614.0 + 60.0 + 3.0 * 60.0);
        // Back to one step above the reserve that held before the stall, within ~4 minutes.
        assert_eq!(ms(p.target), 7.0);
        // Then the old slow decay takes it back to the minimum.
        run(&mut p, t0, 854.0, 854.0 + 10.0 * 60.0);
        assert_eq!(ms(p.target), 5.0);
    }

    #[test]
    fn reserve_that_was_too_small_stays_raised() {
        let t0 = Instant::now();
        let mut p = ReservePolicy::new(RATE, 240, t0);
        // Isolated underruns two minutes apart: each time the held reserve really was too small.
        for k in 1..=3 {
            let at = 120.0 * k as f64;
            run(&mut p, t0, at - 120.0, at);
            p.on_underrun(t0 + Duration::from_secs_f64(at));
        }
        let raised = p.target;
        // No fast drop below "last held reserve + one step".
        run(&mut p, t0, 360.0, 420.0 + 30.0);
        assert_eq!(p.target, raised);
    }

    #[test]
    fn near_miss_raises_once_then_waits_for_the_buffer_to_fill() {
        let t0 = Instant::now();
        let mut p = ReservePolicy::new(RATE, 240, t0); // 5 ms
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        assert_eq!(p.on_trough(200, at(1.0)), None); // 4.2 ms of 5: fine
        assert_eq!(p.on_trough(100, at(1.25)).map(ms), Some(7.0)); // 2.1 ms < half: raise
        // still filling towards 7 ms: low troughs do not raise again
        assert_eq!(p.on_trough(100, at(1.5)), None);
        assert_eq!(p.on_trough(150, at(3.0)), None);
        // the buffer reached the new level, then another near miss raises again
        assert_eq!(p.on_trough(300, at(5.0)), None);
        assert_eq!(p.on_trough(120, at(6.0)).map(ms), Some(9.0));
        // if it never fills, near misses are allowed again after 8 s
        assert_eq!(p.on_trough(100, at(10.0)), None);
        assert_eq!(p.on_trough(100, at(14.5)).map(ms), Some(11.0));
        assert_eq!(p.near_misses, 3);
    }

    #[test]
    fn near_misses_decay_like_underruns() {
        let t0 = Instant::now();
        let mut p = ReservePolicy::new(RATE, 240, t0);
        run(&mut p, t0, 0.0, 300.0);
        p.on_trough(50, t0 + Duration::from_secs(300)); // after a calm stretch: calm = 5 ms
        assert_eq!(ms(p.target), 7.0);
        run(&mut p, t0, 300.25, 300.0 + 10.0 * 60.0);
        assert_eq!(ms(p.target), 5.0);
    }

    #[test]
    fn never_below_minimum_or_above_maximum() {
        let t0 = Instant::now();
        let mut p = ReservePolicy::new(RATE, 576, t0); // 10 ms device period -> 12 ms
        for i in 0..100 {
            p.on_underrun(t0 + Duration::from_millis(i * 100));
        }
        assert_eq!(ms(p.target), 40.0);
        run(&mut p, t0, 10.0, 4.0 * 3600.0);
        assert_eq!(ms(p.target), 12.0);
    }
}
