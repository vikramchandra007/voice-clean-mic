"""Objective evaluation of Voice's noise suppressor against alternatives.

Builds noisy test clips (clean speech + real/synthetic noise at several SNRs), runs every engine
through `voice-bench` (the exact real-time processing chain, frame by frame) and scores:

  * DNSMOS P.835 (Microsoft, non-intrusive): SIG = speech quality, BAK = background noise
    (higher = quieter), OVRL = overall. 1..5 scale.
  * SI-SDR (dB) against the clean reference (higher = closer to the clean voice).
  * Noise left in pauses: level of the output where nobody speaks, relative to the noisy input (dB).
  * Voice level change: output vs clean energy where speech is active (0 dB = voice fully kept).

Usage:  python -I tools/eval.py <project_dir> <dnsmos sig_bak_ovr.onnx>
"""
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt

PROJ = os.path.abspath(sys.argv[1])
DNSMOS = sys.argv[2]
BENCH = os.path.join(PROJ, "target", "release", "voice-bench.exe")
INP = os.path.join(PROJ, "test-audio", "input")
MIX = os.path.join(PROJ, "test-audio", "mixes")
OUT = os.path.join(PROJ, "test-audio", "eval")
os.makedirs(MIX, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
SR = 48000
rng = np.random.default_rng(7)

ENGINES = {  # name -> (bench args, algorithmic delay in samples, extra env)
    "rnnoise": (["rnnoise"], 480, {}),
    "dfn3-upstream": (["dfn3", "0", "100"], 1440, {"DF_THRESH": "-10,30,20"}),  # libDF default gating
    "dfn3": (["dfn3", "0", "100"], 1440, {}),
    "dfn3+pf": (["dfn3", "0.02", "100"], 1440, {}),
    "dfn3ll": (["dfn3ll", "0", "100"], 480, {}),
}


def load(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    assert sr == SR, (p, sr)
    return x.mean(axis=1)


# ---------- synthetic noises (never seen by any model during training) ----------
def keyboard(n):
    """Mechanical-keyboard-like typing: press + release clicks, bursts of typing with pauses."""
    y = np.zeros(n, np.float32)
    t = int(0.2 * SR)
    hp = butter(2, [900, 9000], btype="band", fs=SR, output="sos")
    thump = butter(2, [150, 450], btype="band", fs=SR, output="sos")
    while t < n - SR // 4:
        burst_end = t + int(rng.uniform(1.0, 3.0) * SR)
        while t < min(burst_end, n - SR // 4):
            for dt, amp in ((0, 1.0), (int(rng.uniform(0.06, 0.12) * SR), 0.6)):
                L = int(0.025 * SR)
                env = np.exp(-np.arange(L) / (rng.uniform(0.002, 0.006) * SR))
                click = sosfilt(hp, rng.standard_normal(L)) * env + 0.5 * sosfilt(thump, rng.standard_normal(L)) * env
                s = t + dt
                y[s:s + L] += (amp * rng.uniform(0.6, 1.0) * click).astype(np.float32)
            t += int(rng.uniform(0.08, 0.28) * SR)
        t += int(rng.uniform(0.4, 1.2) * SR)
    return y


def fan_hum(n):
    """PC fan / AC: brown+pink broadband noise, blade tone, plus 50 Hz mains hum with harmonics."""
    w = rng.standard_normal(n)
    brown = np.cumsum(w)
    brown -= np.convolve(brown, np.ones(4800) / 4800, mode="same")
    b, = [butter(1, 4000, fs=SR, output="sos")]
    pinkish = sosfilt(b, w)
    tt = np.arange(n) / SR
    blade = 0.3 * np.sin(2 * np.pi * 157 * tt + 0.3 * np.sin(2 * np.pi * 0.7 * tt))
    hum = sum((0.5 / k) * np.sin(2 * np.pi * 50 * k * tt + k) for k in range(1, 12))
    y = brown / np.std(brown) + 0.6 * pinkish / np.std(pinkish) + blade + 0.8 * hum
    return y.astype(np.float32)


def fit(noise, n):
    if len(noise) < n:
        noise = np.tile(noise, n // len(noise) + 1)
    s = rng.integers(0, len(noise) - n + 1)
    return noise[s:s + n]


def mix(clean, noise, snr):
    ps = np.mean(clean ** 2)
    pn = np.mean(noise ** 2)
    g = np.sqrt(ps / (pn * 10 ** (snr / 10)))
    y = clean + g * noise
    m = np.max(np.abs(y))
    scale = 0.9 / m if m > 0.9 else 1.0
    return (y * scale).astype(np.float32), (clean * scale).astype(np.float32), (g * noise * scale).astype(np.float32)


# ---------- metrics ----------
class Dnsmos:
    def __init__(self, path):
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, x48):
        x = resample_poly(x48, 1, 3).astype(np.float32)
        L = int(9.01 * 16000)
        while len(x) < L:
            x = np.append(x, x)
        hops = int(np.floor(len(x) / 16000) - 9.01) + 1
        res = []
        for i in range(hops):
            seg = x[i * 16000:i * 16000 + L]
            if len(seg) < L:
                continue
            sig, bak, ovr = self.s.run(None, {"input_1": seg[None, :]})[0][0]
            res.append((np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig),
                        np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak),
                        np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr)))
        return np.mean(res, axis=0)


def si_sdr(ref, est):
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return 10 * np.log10(np.sum(t ** 2) / (np.sum((est - t) ** 2) + 1e-12))


def frame_energy(x, n=480):
    k = len(x) // n
    return np.mean(x[:k * n].reshape(k, n) ** 2, axis=1)


def main():
    clean = load(os.path.join(INP, "clean_freesound_33711.wav"))
    n = len(clean)
    noises = {
        "keyboard": keyboard(n),
        "fan+hum": fan_hum(n),
        "freesound2530": fit(load(os.path.join(INP, "noise_freesound_2530.wav")), n),
        "freesound573577": fit(load(os.path.join(INP, "noise_freesound_573577.wav")), n),
    }
    dn = Dnsmos(DNSMOS)
    rows = []
    for nname, noise in noises.items():
        for snr in (0, 5, 10):
            y, c, nz = mix(clean, noise, snr)
            tag = f"{nname}_snr{snr}"
            mp = os.path.join(MIX, tag + ".wav")
            sf.write(mp, y, SR, subtype="FLOAT")
            ce = frame_energy(c)
            act = ce > np.max(ce) * 10 ** (-35 / 10)  # speech-active frames
            pause = ce < np.max(ce) * 10 ** (-55 / 10)  # clear pauses
            ne = frame_energy(nz)
            sig, bak, ovr = dn(y)
            rows.append((tag, "noisy (input)", sig, bak, ovr, si_sdr(c, y), 0.0, 0.0))
            for ename, (args, delay, env) in ENGINES.items():
                op = os.path.join(OUT, f"{tag}_{ename.replace('+', '_').replace('-', '_')}.wav")
                subprocess.run([BENCH, "process", mp, op] + args, check=True, capture_output=True,
                               env={**os.environ, **env})
                o = sf.read(op, dtype="float32")[0]
                o = np.concatenate([o[delay:], np.zeros(delay, np.float32)])[:n]
                k = min(len(o), len(c))
                oe = frame_energy(o[:k])
                m = min(len(oe), len(pause))
                nr = 10 * np.log10((np.mean(oe[:m][pause[:m]]) + 1e-12) / (np.mean(ne[:m][pause[:m]]) + 1e-12))
                vk = 10 * np.log10((np.mean(oe[:m][act[:m]]) + 1e-12) / (np.mean(ce[:m][act[:m]]) + 1e-12))
                s2, b2, o2 = dn(o[:k])
                rows.append((tag, ename, s2, b2, o2, si_sdr(c[:k], o[:k]), nr, vk))
            print(tag, "done", flush=True)

    hdr = f"{'clip':22s} {'engine':14s} {'SIG':>5s} {'BAK':>5s} {'OVRL':>5s} {'SI-SDR':>7s} {'pauseNR':>8s} {'voice_dB':>8s}"
    lines = [hdr]
    for r in rows:
        lines.append(f"{r[0]:22s} {r[1]:14s} {r[2]:5.2f} {r[3]:5.2f} {r[4]:5.2f} {r[5]:7.2f} {r[6]:8.1f} {r[7]:8.2f}")
    lines.append("")
    lines.append("AVERAGE over all clips")
    lines.append(hdr)
    for e in ["noisy (input)"] + list(ENGINES):
        rr = np.array([r[2:] for r in rows if r[1] == e])
        mu = rr.mean(axis=0)
        lines.append(f"{'all':22s} {e:14s} {mu[0]:5.2f} {mu[1]:5.2f} {mu[2]:5.2f} {mu[3]:7.2f} {mu[4]:8.1f} {mu[5]:8.2f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(PROJ, "test-audio", "eval_results.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
