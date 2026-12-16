//! voice-bench: offline evaluation of the noise suppressors used/considered by Voice.
//!
//!   voice-bench process <in.wav> <out.wav> <engine> [post_filter_beta] [strength_pct]
//!       engine = dfn3 | dfn3ll | rnnoise. Runs the exact real-time chain frame by frame
//!       (10 ms hops), prints per-frame CPU time statistics and the real-time factor.
//!   voice-bench batch <manifest.tsv> <engine> [post_filter_beta] [strength_pct]
//!       Processes many files ("in<TAB>out" per line); every file starts from an identical,
//!       untouched copy of the engine (no state carried between files).
//!   voice-bench delay <engine>
//!       Measures the input->output delay of the chain with a click/noise probe.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use voice::denoise::{strength_to_atten_db, Denoiser, Model};
use voice::dsp::{HighPass, Limiter};

trait Engine {
    fn hop(&self) -> usize;
    fn process(&mut self, i: &[f32], o: &mut [f32]);
    /// A pristine copy (call only on an engine that has not processed audio).
    fn fresh(&self) -> Box<dyn Engine>;
}

struct Dfn {
    pause: Option<(voice::dsp::PauseCleaner, voice::dsp::DelayLine)>,
    aligned: Vec<f32>,
    hp_on: bool,
    hp_hz: f32,
    enh: Option<voice::enhance::Enhancer>,
    d: Denoiser,
    hp: HighPass,
    lim: Limiter,
    tmp: Vec<f32>,
}
impl Engine for Dfn {
    fn hop(&self) -> usize {
        self.d.hop_size()
    }
    fn process(&mut self, i: &[f32], o: &mut [f32]) {
        self.tmp.copy_from_slice(i);
        if self.hp_on {
            self.hp.process(&mut self.tmp);
        }
        self.d.process(&self.tmp, o);
        if let Some((pc, dl)) = self.pause.as_mut() {
            dl.process(&self.tmp, &mut self.aligned);
            pc.process(&self.aligned, o, 0.01);
        }
        if let Some(e) = self.enh.as_mut() {
            e.process(o, self.d.last_lsnr());
        }
        self.lim.process(o);
        if std::env::var_os("DF_LSNR").is_some() {
            eprintln!("LSNR {:.2}", self.d.last_lsnr());
        }
    }
    fn fresh(&self) -> Box<dyn Engine> {
        Box::new(Dfn {
            pause: self.pause.clone(),
            aligned: vec![0.0; self.tmp.len()],
            hp_on: self.hp_on,
            hp_hz: self.hp_hz,
            enh: self.enh.as_ref().map(|_| voice::enhance::Enhancer::new(48000.0)),
            d: self.d.clone(),
            hp: HighPass::new(self.hp_hz.max(1.0), 48000.0),
            lim: Limiter::new(48000.0),
            tmp: vec![0.0; self.tmp.len()],
        })
    }
}

struct Rnn {
    st: Box<nnnoiseless::DenoiseState<'static>>,
    a: Vec<f32>,
    b: Vec<f32>,
}
impl Engine for Rnn {
    fn hop(&self) -> usize {
        nnnoiseless::DenoiseState::FRAME_SIZE
    }
    fn process(&mut self, i: &[f32], o: &mut [f32]) {
        for (d, s) in self.a.iter_mut().zip(i) {
            *d = s * 32768.0;
        }
        self.st.process_frame(&mut self.b, &self.a);
        for (d, s) in o.iter_mut().zip(&self.b) {
            *d = s / 32768.0;
        }
    }
    fn fresh(&self) -> Box<dyn Engine> {
        Box::new(Rnn { st: nnnoiseless::DenoiseState::new(), a: vec![0.0; 480], b: vec![0.0; 480] })
    }
}

fn make(engine: &str, pf: f32, strength: f32) -> Result<Box<dyn Engine>> {
    Ok(match engine {
        "dfn3" | "dfn3ll" => {
            let m = if engine == "dfn3" { Model::Standard } else { Model::LowLatency };
            // DF_THRESH=min,max_erb,max_df overrides the gates (e.g. "-10,30,20" = libDF default).
            let th = std::env::var("DF_THRESH").ok().map(|v| {
                let t: Vec<f32> = v.split(',').map(|x| x.parse().unwrap()).collect();
                (t[0], t[1], t[2])
            }).or(Some(voice::denoise::NO_GATING));
            let mut d = Denoiser::with_thresholds(m, pf, th)?;
            d.set_atten_db(strength_to_atten_db(strength));
            let hop = d.hop_size();
            eprintln!("{engine}: hop {hop}, algorithmic delay {} samples", d.delay_samples());
            // HPF_HZ=<cutoff> overrides the 35 Hz rumble filter; HPF_HZ=0 disables it.
            let hp_hz: f32 = std::env::var("HPF_HZ").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            // PAUSE_FLOOR=<dB> enables the pause cleaner (e.g. -12).
            let pause = std::env::var("PAUSE_FLOOR").ok().and_then(|v| v.parse::<f32>().ok()).map(|f| {
                (voice::dsp::PauseCleaner::new(f), voice::dsp::DelayLine::new(d.delay_samples()))
            });
            Box::new(Dfn {
                pause,
                aligned: vec![0.0; hop],
                hp_on: hp_hz > 0.0,
                hp_hz,
                enh: std::env::var_os("ENHANCE").map(|_| voice::enhance::Enhancer::new(48000.0)),
                d,
                hp: HighPass::new(hp_hz.max(1.0), 48000.0),
                lim: Limiter::new(48000.0),
                tmp: vec![0.0; hop],
            })
        }
        "rnnoise" => Box::new(Rnn {
            st: nnnoiseless::DenoiseState::new(),
            a: vec![0.0; 480],
            b: vec![0.0; 480],
        }),
        _ => bail!("unknown engine {engine}"),
    })
}

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| path.to_string())?;
    let spec = r.spec();
    if spec.sample_rate != 48000 {
        bail!("{path}: need 48 kHz input, got {}", spec.sample_rate);
    }
    let ch = spec.channels as usize;
    let s: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|x| x.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    Ok(s.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect())
}

fn write_wav(path: &str, s: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &x in s {
        w.write_sample(x)?;
    }
    w.finalize()?;
    Ok(())
}

fn run(e: &mut dyn Engine, input: &[f32]) -> (Vec<f32>, Vec<f64>) {
    let hop = e.hop();
    let mut out = vec![0.0; input.len() / hop * hop];
    let mut times = Vec::with_capacity(input.len() / hop);
    for (i, o) in input.chunks_exact(hop).zip(out.chunks_exact_mut(hop)) {
        let t = Instant::now();
        e.process(i, o);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    (out, times)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("process") => {
            let (inp, outp, eng) = (&args[2], &args[3], &args[4]);
            let pf: f32 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0.0);
            let strength: f32 = args.get(6).map(|s| s.parse()).transpose()?.unwrap_or(100.0);
            let input = read_wav(inp)?;
            let t0 = Instant::now();
            let mut e = make(eng, pf, strength)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1e3;
            // Warm-up pass so the timing below reflects steady state.
            let _ = run(e.as_mut(), &input[..input.len().min(48000)]);
            let mut e = make(eng, pf, strength)?;
            let (out, mut times) = run(e.as_mut(), &input);
            write_wav(outp, &out)?;
            let n = times.len();
            let mean = times.iter().sum::<f64>() / n as f64;
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p99 = times[(n as f64 * 0.99) as usize];
            let max = times[n - 1];
            println!(
                "{eng}: model load {load_ms:.0} ms | per 10 ms frame: mean {mean:.3} ms, p99 {p99:.3} ms, max {max:.3} ms | RTF {:.3} (one core) | ~{:.1}% of the whole 20-thread CPU",
                mean / 10.0,
                mean / 10.0 * 100.0 / 20.0
            );
        }
        Some("batch") => {
            let manifest = std::fs::read_to_string(&args[2])?;
            let eng = &args[3];
            let pf: f32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0.0);
            let strength: f32 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(100.0);
            let proto = make(eng, pf, strength)?;
            let mut n = 0;
            for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
                let (inp, outp) = line.split_once('\t').context("manifest line needs in<TAB>out")?;
                let input = read_wav(inp.trim())?;
                let mut e = proto.fresh();
                let (out, _) = run(e.as_mut(), &input);
                write_wav(outp.trim(), &out)?;
                n += 1;
            }
            println!("{eng}: processed {n} files");
        }
        Some("delay") => {
            // Probe: white-ish noise burst; delay = argmax of cross-correlation(input, output).
            // Strength 0 (6 dB limit) so the output is mostly a scaled copy of the input.
            let eng = &args[2];
            let mut e = make(eng, 0.0, 0.0)?;
            let mut x = vec![0.0f32; 48000 * 2];
            let mut seed: u32 = 12345;
            for v in x.iter_mut().skip(24000).take(48000) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2;
            }
            let (y, _) = run(e.as_mut(), &x);
            let mut best = (0usize, f64::MIN);
            for lag in 0..4000 {
                let c: f64 = (24000..72000).map(|i| x[i] as f64 * y[i + lag] as f64).sum();
                if c > best.1 {
                    best = (lag, c);
                }
            }
            println!("{eng}: measured delay {} samples = {:.2} ms", best.0, best.0 as f64 / 48.0);
        }
        _ => bail!("usage: voice-bench process <in> <out> <dfn3|dfn3ll|rnnoise> [pf] [strength] | delay <engine>"),
    }
    Ok(())
}
