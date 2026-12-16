//! voice-probe: device/latency test tool for Voice.
//!
//!   voice-probe list
//!       All audio endpoints with their shared-mode format and engine periods.
//!   voice-probe record <secs> <out_dir> <spec>...
//!       Records several sources at once (e.g. the raw mic and "CABLE Output") to WAV files.
//!       spec = "in:<name part>" (recording device) or "loop:<name part>" (what an output plays).
//!   voice-probe e2e <test.wav> <out_dir> [ll|std]
//!       Runs the real Voice engine headless: plays <test.wav> into VB-CABLE, lets the engine read
//!       it back from "CABLE Output" as if it were a microphone, sends the result to two silent
//!       virtual outputs (main + "Hear myself") and records everything with hardware timestamps.
//!       Reports true end-to-end latency, buffer underruns and CPU use.
//!   voice-probe cable <test.wav> <out_dir>
//!       Measures VB-CABLE's own latency (CABLE Input -> CABLE Output).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use voice::audio::{self, Capture, ComGuard, DeviceInfo, Dir, Render};
use voice::denoise::{Denoiser, Model, MODEL_RATE};
use voice::dsp::StreamResampler;
use voice::engine::{Controls, EngineConfig, EngineHandle};

fn find(dir: Dir, needle: &str) -> Result<DeviceInfo> {
    let list = audio::list_devices(dir)?;
    let n = needle.to_lowercase();
    list.iter()
        .find(|d| d.name.to_lowercase() == n)
        .or_else(|| list.iter().find(|d| d.name.to_lowercase().contains(&n)))
        .cloned()
        .ok_or_else(|| anyhow!("no {dir:?} device matching '{needle}'"))
}

struct Recording {
    name: String,
    rate: u32,
    samples: Vec<f32>,
    /// (sample index, QPC time in 100 ns) for each packet batch.
    stamps: Vec<(usize, u64)>,
}

impl Recording {
    fn time_of(&self, i: usize) -> f64 {
        let k = match self.stamps.binary_search_by(|(s, _)| s.cmp(&i)) {
            Ok(k) => k,
            Err(0) => 0,
            Err(k) => k - 1,
        };
        let (s, t) = self.stamps[k];
        t as f64 / 1e7 + (i as f64 - s as f64) / self.rate as f64
    }

    fn save(&self, dir: &str) -> Result<String> {
        let path = format!("{dir}/{}.wav", self.name);
        let spec = hound::WavSpec { channels: 1, sample_rate: self.rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(&path, spec)?;
        for &x in &self.samples {
            w.write_sample(x)?;
        }
        w.finalize()?;
        Ok(path)
    }
}

/// Starts recording `dev` (capture, or loopback of a render device) on its own thread.
fn start_recorder(name: &str, dev: DeviceInfo, loopback: bool, stop: Arc<AtomicBool>) -> JoinHandle<Result<Recording>> {
    let name = name.to_string();
    std::thread::spawn(move || -> Result<Recording> {
        let _com = ComGuard::new();
        let mut cap = Capture::open(Some(&dev.id), loopback, false)?;
        let rate = cap.format.rate;
        let ch = cap.format.channels;
        let mut rec = Recording { name, rate, samples: Vec::new(), stamps: Vec::new() };
        let mut inter = Vec::new();
        cap.start()?;
        while !stop.load(Ordering::Acquire) {
            cap.wait(2);
            inter.clear();
            let info = cap.read(&mut inter)?;
            if info.frames > 0 {
                if let Some(q) = info.first_qpc {
                    rec.stamps.push((rec.samples.len(), q));
                }
                rec.samples.extend(inter.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
            } else if loopback {
                // Loopback delivers nothing while the output is idle; keep the timeline continuous.
            }
        }
        Ok(rec)
    })
}

fn read_wav_48k_mono(path: &str) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| path.to_string())?;
    let spec = r.spec();
    if spec.sample_rate != 48000 {
        bail!("{path}: test file must be 48 kHz");
    }
    let ch = spec.channels as usize;
    let s: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let k = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|x| x.map(|v| v as f32 * k)).collect::<Result<_, _>>()?
        }
    };
    Ok(s.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect())
}

/// Plays mono 48 kHz audio on a render device, then 0.5 s of silence.
fn play(dev: DeviceInfo, audio_48k: Vec<f32>) -> JoinHandle<Result<()>> {
    std::thread::spawn(move || -> Result<()> {
        let _com = ComGuard::new();
        let mut r = Render::open(Some(&dev.id), false)?;
        if r.format.rate != 48000 {
            bail!("player expects a 48 kHz device");
        }
        let mut pos = 0;
        let total = audio_48k.len() + 24000;
        let pad = r.buffer_frames as usize;
        r.write_mono(&vec![0.0; r.period_frames as usize])?;
        r.start()?;
        while pos < total {
            r.wait(200);
            let free = pad - r.padding()? as usize;
            let n = free.min(total - pos);
            let chunk: Vec<f32> = (pos..pos + n).map(|i| audio_48k.get(i).copied().unwrap_or(0.0)).collect();
            r.write_mono(&chunk)?;
            pos += n;
        }
        std::thread::sleep(Duration::from_millis(300));
        Ok(())
    })
}

/// Finds the delay (seconds) of `out` relative to `reference` using their hardware timestamps:
/// cross-correlation over 1-second windows that contain signal. Returns one value per window.
fn measure_delay(reference: &Recording, out: &Recording, max_delay_s: f64) -> Vec<f64> {
    assert_eq!(reference.rate, out.rate);
    let rate = reference.rate as f64;
    let win = reference.rate as usize;
    let max_lag = (max_delay_s * rate) as isize;
    let mut res = Vec::new();
    let mut start = 0;
    while start + win < reference.samples.len() {
        let seg = &reference.samples[start..start + win];
        let energy: f64 = seg.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / win as f64;
        if energy > 1e-5 && !out.stamps.is_empty() {
            // Index in `out` that has the same timestamp as reference[start].
            let t0 = reference.time_of(start);
            let (s0, q0) = out.stamps[0];
            let j0 = s0 as f64 + (t0 - q0 as f64 / 1e7) * rate;
            // Refine j0 with the closest packet stamp.
            let k = out.stamps.partition_point(|(_, q)| (*q as f64 / 1e7) <= t0).saturating_sub(1);
            let (sk, qk) = out.stamps[k];
            let j0 = if k < out.stamps.len() { sk as f64 + (t0 - qk as f64 / 1e7) * rate } else { j0 };
            let j0 = j0.round() as isize;
            // Coarse search on 8x decimated signals, then exact search around it.
            let dec = |x: &[f32], i: isize, n: usize| -> Vec<f64> {
                (0..n / 8)
                    .map(|k| {
                        let b = i + (k * 8) as isize;
                        (0..8).map(|m| {
                            let idx = b + m;
                            if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] as f64 } else { 0.0 }
                        }).sum::<f64>()
                    })
                    .collect()
            };
            let rd = dec(&reference.samples, start as isize, win);
            let mut best = (0isize, f64::MIN);
            for lag in (0..max_lag).step_by(8) {
                let od = dec(&out.samples, j0 + lag, win);
                let c: f64 = rd.iter().zip(&od).map(|(a, b)| a * b).sum();
                if c > best.1 {
                    best = (lag, c);
                }
            }
            let mut fine = (best.0, f64::MIN);
            for lag in (best.0 - 16).max(0)..best.0 + 16 {
                let c: f64 = (0..win)
                    .map(|i| {
                        let j = j0 + lag + i as isize;
                        if j >= 0 && (j as usize) < out.samples.len() { seg[i] as f64 * out.samples[j as usize] as f64 } else { 0.0 }
                    })
                    .sum();
                if c > fine.1 {
                    fine = (lag, c);
                }
            }
            if fine.1 > 0.0 {
                res.push(fine.0 as f64 / rate);
            }
        }
        start += win;
    }
    res
}

fn summary(v: &[f64]) -> String {
    if v.is_empty() {
        return "no measurement (no signal found)".into();
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!(
        "median {:.1} ms, min {:.1} ms, max {:.1} ms ({} windows)",
        s[s.len() / 2] * 1e3,
        s[0] * 1e3,
        s[s.len() - 1] * 1e3,
        s.len()
    )
}

fn process_cpu_s() -> f64 {
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    unsafe {
        let _ = GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u);
    }
    let f = |t: FILETIME| (((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64) as f64 / 1e7;
    f(k) + f(u)
}

fn main() -> Result<()> {
    voice::logger::init(true);
    let _com = ComGuard::new();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("list") => {
            for dir in [Dir::Capture, Dir::Render] {
                let def = audio::default_device(dir)?.map(|d| d.id);
                println!("== {dir:?} ==");
                for d in audio::list_devices(dir)? {
                    let mark = if Some(&d.id) == def.as_ref() { "*" } else { " " };
                    let info = if dir == Dir::Capture {
                        Capture::open(Some(&d.id), false, true).map(|c| {
                            format!("{} Hz {} ch {:?} period {} buf {}", c.format.rate, c.format.channels, c.format.kind, c.period_frames, c.buffer_frames)
                        })
                    } else {
                        Render::open(Some(&d.id), true).map(|r| {
                            format!("{} Hz {} ch {:?} period {} buf {} low-latency {}", r.format.rate, r.format.channels, r.format.kind, r.period_frames, r.buffer_frames, r.low_latency)
                        })
                    };
                    let per = audio::engine_periods(dir, &d.id).map(|p| format!("engine periods default/fund/min/max {:?}", p)).unwrap_or_default();
                    println!("{mark} {} | {} | {per}", d.name, info.unwrap_or_else(|e| format!("open failed: {e:#}")));
                }
            }
        }
        Some("record") => {
            let secs: f64 = args[2].parse()?;
            let out_dir = &args[3];
            std::fs::create_dir_all(out_dir)?;
            let stop = Arc::new(AtomicBool::new(false));
            let mut hs = Vec::new();
            for spec in &args[4..] {
                let (lb, needle) = match spec.split_once(':') {
                    Some(("loop", n)) => (true, n),
                    Some(("in", n)) => (false, n),
                    _ => bail!("spec must be in:<name> or loop:<name>"),
                };
                let dev = find(if lb { Dir::Render } else { Dir::Capture }, needle)?;
                let fname: String = needle.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
                println!("recording {} ({})", dev.name, if lb { "loopback" } else { "input" });
                hs.push(start_recorder(&fname, dev, lb, stop.clone()));
            }
            std::thread::sleep(Duration::from_secs_f64(secs));
            stop.store(true, Ordering::Release);
            for h in hs {
                let r = h.join().unwrap()?;
                let rms = (r.samples.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / r.samples.len().max(1) as f64).sqrt();
                let pk = r.samples.iter().fold(0f32, |m, x| m.max(x.abs()));
                println!("{}: {} samples @ {} Hz, RMS {:.1} dBFS, peak {:.1} dBFS -> {}", r.name, r.samples.len(), r.rate,
                    20.0 * rms.max(1e-9).log10(), 20.0 * (pk as f64).max(1e-9).log10(), r.save(out_dir)?);
            }
        }
        Some("e2e") | Some("cable") => {
            let e2e = args[1] == "e2e";
            let test = read_wav_48k_mono(&args[2])?;
            let out_dir = &args[3];
            std::fs::create_dir_all(out_dir)?;
            let model = if args.get(4).map(String::as_str) == Some("std") { Model::Standard } else { Model::LowLatency };
            let cable_in = audio::list_devices(Dir::Render)?
                .into_iter()
                .find(|d| audio::is_vb_cable_render(&d.name) && !d.name.contains("16 Ch"))
                .ok_or_else(|| anyhow!("VB-CABLE not found"))?;
            let cable_out = find(Dir::Capture, "CABLE Output")?;
            let stop = Arc::new(AtomicBool::new(false));
            let mut engine = None;
            let mut recs = vec![start_recorder("app_input_cable_output", cable_out.clone(), false, stop.clone())];
            if e2e {
                // Silent virtual outputs whose playback can be recorded via loopback.
                let main_out = find(Dir::Render, &std::env::var("MAIN_OUT").unwrap_or("Steam Streaming Speakers".into()))?;
                let mon_out = find(Dir::Render, &std::env::var("MON_OUT").unwrap_or("Voicemeeter AUX Input".into()))?;
                println!("engine: in='{}' main='{}' monitor='{}' model={model:?}", cable_out.name, main_out.name, mon_out.name);
                let controls = Arc::new(Controls::new(true, 100.0, 100.0));
                engine = Some(EngineHandle::start(
                    EngineConfig { input: Some(cable_out.id.clone()), output: Some(main_out.id.clone()), monitor_enabled: true, monitor: Some(mon_out.id.clone()), model },
                    controls,
                ));
                recs.push(start_recorder("app_output_main", main_out, true, stop.clone()));
                recs.push(start_recorder("app_output_monitor", mon_out, true, stop.clone()));
                // Let the model load and the streams settle.
                let t = Instant::now();
                while !engine.as_ref().unwrap().status().running && t.elapsed() < Duration::from_secs(10) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                std::thread::sleep(Duration::from_millis(1500));
            } else {
                recs.push(start_recorder("cable_input_loopback", cable_in.clone(), true, stop.clone()));
                std::thread::sleep(Duration::from_millis(500));
            }
            let cpu0 = process_cpu_s();
            let t0 = Instant::now();
            play(cable_in, test).join().unwrap()?;
            let wall = t0.elapsed().as_secs_f64();
            let cpu = process_cpu_s() - cpu0;
            std::thread::sleep(Duration::from_millis(500));
            let status = engine.as_ref().map(|e| e.status());
            stop.store(true, Ordering::Release);
            let recs: Vec<Recording> = recs.into_iter().map(|h| h.join().unwrap()).collect::<Result<_>>()?;
            for r in &recs {
                println!("saved {}", r.save(out_dir)?);
            }
            if e2e {
                let st = status.unwrap();
                let (src, main, mon) = (&recs[0], &recs[1], &recs[2]);
                println!("\nLATENCY (mic packet timestamp -> output engine timestamp, measured on the audio):");
                println!("  to main output (what Discord gets, before VB-CABLE): {}", summary(&measure_delay(src, main, 0.3)));
                println!("  to 'Hear myself' output (before headphone hardware): {}", summary(&measure_delay(src, mon, 0.3)));
                for (n, p) in [("main", &st.output), ("monitor", &st.monitor)] {
                    if let Some(p) = p {
                        println!("  {n}: engine estimate {:.1} ms, underruns {}, low-latency {}, period {:.2} ms, drift correction {:+.0} ppm, error {:?}",
                            p.latency_ms, p.underruns, p.low_latency, p.period_ms, p.drift_ppm, p.error);
                    }
                }
                let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as f64;
                println!("\nCPU: {:.2} s over {:.1} s = {:.1} % of one core = {:.2} % of the whole CPU ({} threads) [includes the 3 test recorders + player]",
                    cpu, wall, cpu / wall * 100.0, cpu / wall * 100.0 / cores, cores);
                let m = &engine.as_ref().unwrap().meters;
                println!("AI model time per 10 ms frame: avg {:.2} ms, max {:.2} ms (last 1 s)", m.dsp_ms_avg.load(), m.dsp_ms_max.load());
                engine.unwrap().shutdown();
            } else {
                println!("\nVB-CABLE latency (CABLE Input engine -> CABLE Output capture): {}", summary(&measure_delay(&recs[1], &recs[0], 0.5)));
            }
        }
        Some("soak") => {
            // voice-probe soak <seconds> <mic> <main output> [<monitor output>]
            // Runs the real engine from a microphone to the given outputs (use silent virtual devices,
            // never VB-CABLE: that is the Discord mic) and reports dropouts + AI timing every 10 s.
            // Nothing is recorded or saved.
            let secs: u64 = args[2].parse()?;
            let mic = find(Dir::Capture, &args[3])?;
            let main_out = find(Dir::Render, &args[4])?;
            if audio::is_vb_cable_render(&main_out.name) {
                bail!("refusing to soak-test into VB-CABLE (it is the Discord microphone)");
            }
            let mon = args.get(5).map(|n| find(Dir::Render, n)).transpose()?;
            println!("soak {secs} s: mic='{}' main='{}' monitor={:?}", mic.name, main_out.name, mon.as_ref().map(|d| d.name.clone()));
            let controls = Arc::new(Controls::new(true, 100.0, 0.0));
            let engine = EngineHandle::start(
                EngineConfig {
                    input: Some(mic.id.clone()),
                    output: Some(main_out.id.clone()),
                    monitor_enabled: mon.is_some(),
                    monitor: mon.map(|d| d.id),
                    model: Model::LowLatency,
                },
                controls,
            );
            let t0 = Instant::now();
            let (mut last_main, mut last_mon) = (0u32, 0u32);
            while t0.elapsed() < Duration::from_secs(secs) {
                std::thread::sleep(Duration::from_secs(10));
                let st = engine.status();
                let m = &engine.meters;
                let um = st.output.as_ref().map(|p| p.underruns).unwrap_or(0);
                let un = st.monitor.as_ref().map(|p| p.underruns).unwrap_or(0);
                println!(
                    "t={:>4}s | dropouts main {:>3} (+{}) monitor {:>3} (+{}) | AI avg {:.2} ms, slowest {:.2} ms | main latency {:.1} ms{}",
                    t0.elapsed().as_secs(), um, um - last_main, un, un - last_mon, m.dsp_ms_avg.load(), m.dsp_ms_peak.swap(0.0),
                    st.output.as_ref().map(|p| p.latency_ms).unwrap_or(0.0),
                    st.error.as_ref().map(|e| format!(" | ERROR {e}")).unwrap_or_default()
                );
                (last_main, last_mon) = (um, un);
            }
            engine.shutdown();
            log::logger().flush();
        }
        Some("vol") => {
            // Read-only: Windows volume slider, mute and boost range of every recording device.
            use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
            use windows::Win32::Media::Audio::{eCapture, IMMDeviceEnumerator, MMDeviceEnumerator, DEVICE_STATE_ACTIVE};
            use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_ALL};
            unsafe {
                let e: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
                let coll = e.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)?;
                let names = audio::list_devices(Dir::Capture)?;
                for i in 0..coll.GetCount()? {
                    let dev = coll.Item(i)?;
                    let id = dev.GetId()?.to_string()?;
                    let name = names.iter().find(|d| d.id == id).map(|d| d.name.clone()).unwrap_or(id);
                    let v: IAudioEndpointVolume = dev.Activate(CLSCTX_ALL, None)?;
                    let scalar = v.GetMasterVolumeLevelScalar()?;
                    let db = v.GetMasterVolumeLevel()?;
                    let mute = v.GetMute()?.as_bool();
                    let (mut lo, mut hi, mut step) = (0f32, 0f32, 0f32);
                    let _ = v.GetVolumeRange(&mut lo, &mut hi, &mut step);
                    println!("{name}: slider {:.0} %, gain {:+.1} dB (range {:+.1}..{:+.1} dB), muted: {mute}", scalar * 100.0, db, lo, hi);
                }
            }
        }
        Some("renderlat") => {
            // Opens an output exactly like the engine does and plays *silence* for 3 s, measuring
            // with the device clock how long a sample takes from being handed to Windows until it
            // is played. Nothing audible is produced.
            let dev = find(Dir::Render, &args[2])?;
            let mut r = Render::open(Some(&dev.id), true)?;
            let rate = r.format.rate as f64;
            let period = r.period_frames as usize;
            let target = period + period.min((rate * 0.003) as usize);
            let zeros = vec![0.0f32; r.buffer_frames as usize];
            r.write_mono(&zeros[..target])?;
            let mut written = target;
            r.start()?;
            let (mut sum, mut n, mut mx) = (0.0f64, 0u32, 0.0f64);
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(3) {
                r.wait(200);
                let pad = r.padding()? as usize;
                let need = target.saturating_sub(pad);
                r.write_mono(&zeros[..need])?;
                written += need;
                if t0.elapsed() > Duration::from_millis(500) {
                    let (pos, _) = r.clock_position()?;
                    let d = (written as f64 - pos) / rate * 1e3;
                    sum += d;
                    mx = f64::max(mx, d);
                    n += 1;
                }
            }
            println!("{}: low-latency {}, period {:.2} ms, we queue {:.2} ms; handed-to-Windows -> played: avg {:.2} ms, max {:.2} ms",
                dev.name, r.low_latency, period as f64 / rate * 1e3, target as f64 / rate * 1e3, sum / n as f64, mx);
        }
        Some("capage") => {
            // How old microphone packets are when an app receives them (3 s, nothing saved).
            let dev = find(Dir::Capture, &args[2])?;
            let mut c = Capture::open(Some(&dev.id), false, true)?;
            c.start()?;
            let mut v = Vec::new();
            let mut buf = Vec::new();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(3) {
                if c.wait(200) {
                    buf.clear();
                    let info = c.read(&mut buf)?;
                    if let Some(q) = info.first_qpc {
                        if t0.elapsed() > Duration::from_millis(300) {
                            v.push((audio::qpc_now_hns() as f64 - q as f64) / 1e4);
                        }
                    }
                }
            }
            let avg = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let mx = v.iter().cloned().fold(0.0, f64::max);
            println!("{}: packet age when received avg {:.2} ms, max {:.2} ms ({} packets)", dev.name, avg, mx, v.len());
        }
        Some("loopcal") => {
            // Plays clicks on a render device, records its loopback, and compares the loopback
            // timestamps with the time IAudioClock says each click is played.
            let dev = find(Dir::Render, &args[2])?;
            let stop = Arc::new(AtomicBool::new(false));
            let rec = start_recorder("loopcal", dev.clone(), true, stop.clone());
            std::thread::sleep(Duration::from_millis(300));
            let mut r = Render::open(Some(&dev.id), false)?;
            let rate = r.format.rate as f64;
            let mut written = 0usize;
            let mut clicks = Vec::new(); // frame index of each click
            r.write_mono(&vec![0.0; r.period_frames as usize])?;
            written += r.period_frames as usize;
            r.start()?;
            let mut play_times = Vec::new();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(6) {
                r.wait(200);
                let pad = r.padding()? as usize;
                let n = (2 * r.period_frames as usize).saturating_sub(pad);
                let mut buf = vec![0.0f32; n];
                for (i, b) in buf.iter_mut().enumerate() {
                    if (written + i) % (rate as usize / 2) == 0 && written + i > 0 {
                        *b = 0.8;
                        clicks.push(written + i);
                    }
                }
                r.write_mono(&buf)?;
                written += n;
                let (pos, qpc) = r.clock_position()?;
                play_times.push((pos, qpc));
            }
            std::thread::sleep(Duration::from_millis(300));
            stop.store(true, Ordering::Release);
            let rec = rec.join().unwrap()?;
            // Clock model: frame f plays at qpc + (f - pos)/rate (use the last reading).
            let (pos, qpc) = *play_times.last().unwrap();
            let play_t = |f: usize| qpc as f64 / 1e7 + (f as f64 - pos) / rate;
            let mut found = rec.samples.iter().enumerate().filter(|(_, x)| x.abs() > 0.4).map(|(i, _)| i).collect::<Vec<_>>();
            found.dedup_by(|a, b| *a - *b < 1000);
            let mut diffs = Vec::new();
            for (k, &i) in found.iter().enumerate() {
                if let Some(&f) = clicks.get(k) {
                    diffs.push((rec.time_of(i) - play_t(f)) * 1e3);
                }
            }
            println!("{}: loopback timestamp minus IAudioClock play time per click (ms): {:?}", dev.name,
                diffs.iter().map(|d| (d * 10.0).round() / 10.0).collect::<Vec<_>>());
            println!("stream latency reported: {:.1} ms, period {} frames, buffer {} frames", r.stream_latency_hns() as f64 / 1e4, r.period_frames, r.buffer_frames);
        }
        Some("denoise-batch") => {
            if args.len() < 4 {
                bail!("usage: voice-probe denoise-batch <in_dir> <out_dir> [atten_db]");
            }
            let in_dir = std::path::Path::new(&args[2]);
            let out_dir = std::path::Path::new(&args[3]);
            let atten_db: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(36.0);
            std::fs::create_dir_all(out_dir)?;
            let mut denoiser = Denoiser::new(Model::LowLatency, 0.02)?;
            denoiser.set_atten_db(atten_db);
            let mut count = 0usize;
            for entry in std::fs::read_dir(in_dir)? {
                let path = entry?.path();
                if path.extension().and_then(|e| e.to_str()) != Some("wav") {
                    continue;
                }
                let mut reader = hound::WavReader::open(&path)?;
                let spec = reader.spec();
                let raw: Vec<f32> = match spec.sample_format {
                    hound::SampleFormat::Float => reader.samples::<f32>().collect::<std::result::Result<_, _>>()?,
                    hound::SampleFormat::Int => {
                        let scale = 1.0 / ((1i64 << (spec.bits_per_sample - 1)) as f32);
                        reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<std::result::Result<_, _>>()?
                    }
                };
                let ch = spec.channels.max(1) as usize;
                let mono: Vec<f32> = if ch == 1 {
                    raw
                } else {
                    raw.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
                };
                // Upsample to 48 kHz -> DeepFilterNet3 -> downsample back to original rate (16 kHz)
                let mut buf48 = Vec::new();
                if spec.sample_rate != MODEL_RATE {
                    let mut up = StreamResampler::new(spec.sample_rate, MODEL_RATE, 160, 1.001)?;
                    up.process(&mono, &mut buf48);
                } else {
                    buf48 = mono;
                }
                // Reset RNN state via 10 silent warmup hops between unrelated files
                let zeros = [0.0f32; 480];
                let mut hop_out = [0.0f32; 480];
                for _ in 0..10 {
                    denoiser.process(&zeros, &mut hop_out);
                }
                let pad_n = (480 - (buf48.len() % 480)) % 480;
                buf48.resize(buf48.len() + pad_n + 480 * 4, 0.0);
                let mut clean48 = Vec::with_capacity(buf48.len());
                for chunk in buf48.chunks_exact(480) {
                    denoiser.process(chunk, &mut hop_out);
                    clean48.extend_from_slice(&hop_out);
                }
                let mut out_sig = Vec::new();
                if spec.sample_rate != MODEL_RATE {
                    let mut dn = StreamResampler::new(MODEL_RATE, spec.sample_rate, 480, 1.001)?;
                    dn.process(&clean48, &mut out_sig);
                } else {
                    out_sig = clean48;
                }
                let out_path = out_dir.join(path.file_name().unwrap());
                let out_spec = hound::WavSpec {
                    channels: 1,
                    sample_rate: spec.sample_rate,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                };
                let mut w = hound::WavWriter::create(&out_path, out_spec)?;
                for &x in &out_sig {
                    w.write_sample((x.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
                }
                w.finalize()?;
                count += 1;
            }
            println!("Denoised {count} WAV files at atten_db={atten_db:.1} dB -> {}", out_dir.display());
        }
        Some("list-apps") => {
            let apps = audio::list_audio_apps();
            println!("Detected {} apps:", apps.len());
            for a in apps {
                let tag = if a.is_playing { "PLAYING" } else { "idle   " };
                println!("  [{tag}] pid={:<6} {} ({})", a.root_pid, a.display_name, a.exe);
            }
        }
        Some("play-wav") => {
            if args.len() < 3 {
                bail!("usage: voice-probe play-wav <in.wav> [gain] [device_needle]");
            }
            let wav_path = &args[2];
            let gain: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let dev_id = if let Some(needle) = args.get(4) {
                Some(find(Dir::Render, needle)?.id)
            } else {
                None
            };
            let mut reader = hound::WavReader::open(wav_path).with_context(|| wav_path.clone())?;
            let spec = reader.spec();
            let raw: Vec<f32> = match spec.sample_format {
                hound::SampleFormat::Float => reader.samples::<f32>().collect::<std::result::Result<_, _>>()?,
                hound::SampleFormat::Int => {
                    let scale = 1.0 / ((1i64 << (spec.bits_per_sample - 1)) as f32);
                    reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<std::result::Result<_, _>>()?
                }
            };
            let ch = spec.channels.max(1) as usize;
            let mono: Vec<f32> = if ch == 1 {
                raw
            } else {
                raw.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
            };
            let mut r = Render::open(dev_id.as_deref(), false)?;
            let mut samples = Vec::new();
            if spec.sample_rate != r.format.rate {
                let mut res = StreamResampler::new(spec.sample_rate, r.format.rate, 480, 1.001)?;
                res.process(&mono, &mut samples);
            } else {
                samples = mono;
            }
            for x in &mut samples {
                *x = (*x * gain).clamp(-0.98, 0.98);
            }
            let pid = std::process::id();
            println!("PLAYING pid={pid} rate={} frames={} ({:.2}s) file={wav_path}", r.format.rate, samples.len(), samples.len() as f64 / r.format.rate as f64);
            let total = samples.len() + (r.format.rate as usize / 4);
            let pad = r.buffer_frames as usize;
            let mut pos = 0usize;
            r.write_mono(&vec![0.0; r.period_frames as usize])?;
            r.start()?;
            while pos < total {
                r.wait(100);
                let free = pad.saturating_sub(r.padding()? as usize);
                if free == 0 {
                    continue;
                }
                let n = free.min(total - pos);
                let chunk: Vec<f32> = (pos..pos + n).map(|i| samples.get(i).copied().unwrap_or(0.0)).collect();
                r.write_mono(&chunk)?;
                pos += n;
            }
            std::thread::sleep(Duration::from_millis(200));
            println!("DONE pid={pid}");
        }
        Some("proc-loopback") => {
            if args.len() < 6 {
                bail!("usage: voice-probe proc-loopback <include|exclude> <pid> <secs> <out.wav>");
            }
            let include = match args[2].as_str() {
                "include" => true,
                "exclude" => false,
                other => bail!("expected 'include' or 'exclude', got '{other}'"),
            };
            let pid: u32 = args[3].parse()?;
            let secs: f64 = args[4].parse()?;
            let out_path = &args[5];
            let label = format!("{} pid={pid}", if include { "include" } else { "exclude" });
            let mut cap = Capture::open_process_loopback(pid, include, &label)?;
            let rate = cap.format.rate;
            let ch = cap.format.channels;
            let mut inter = Vec::new();
            let mut mono = Vec::with_capacity((rate as f64 * (secs + 0.5)) as usize);
            cap.start()?;
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs_f64(secs) {
                cap.wait(20);
                inter.clear();
                let info = cap.read(&mut inter)?;
                if info.frames > 0 {
                    mono.extend(inter.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
                }
            }
            let rms = (mono.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / mono.len().max(1) as f64).sqrt();
            let pk = mono.iter().fold(0f32, |m, x| m.max(x.abs()));
            if let Some(parent) = std::path::Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(out_path, spec)?;
            for &x in &mono {
                w.write_sample((x.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
            }
            w.finalize()?;
            println!(
                "proc-loopback ({label}): {} samples ({:.2}s) @ {} Hz | RMS {:.1} dBFS | peak {:.1} dBFS -> {out_path}",
                mono.len(),
                mono.len() as f64 / rate as f64,
                rate,
                20.0 * rms.max(1e-9).log10(),
                20.0 * (pk as f64).max(1e-9).log10()
            );
        }
        _ => bail!("usage: voice-probe list | list-apps | play-wav <in.wav> [gain] | proc-loopback <include|exclude> <pid> <secs> <out.wav> | record <secs> <dir> <in:name|loop:name>... | e2e <test.wav> <dir> [ll|std] | cable <test.wav> <dir> | denoise-batch <in_dir> <out_dir> [atten_db]"),
    }
    Ok(())
}
