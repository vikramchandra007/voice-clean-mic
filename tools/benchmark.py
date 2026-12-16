"""Blind, multi-speaker benchmark of Voice's noise suppression (and alternatives).

Design (fixed before looking at any result):
  * 40 clean clips from different speakers (Microsoft DNS-Challenge ICASSP-2020 test set,
    16 kHz -> 48 kHz).
  * Two noise sets, reported separately:
      A "never seen": your own two keyboard/room recordings + two synthetic noises (typing,
        fan + 50 Hz hum). No model can have trained on these.
      B "public": 60 ESC-50 clips, 20 everyday categories (typing, clicks, clock, vacuum,
        washing machine, door, footsteps, dog, baby, sipping, can, engine, airplane, rain,
        fire, toilet, siren, saw, helicopter, glass). May overlap DeepFilterNet's training
        material (both come from Freesound) -> possible advantage for DeepFilterNet.
  * SNR 0 / 5 / 10 / 20 dB (active speech level vs noise level), every clip at every SNR,
    noise picked round-robin with a fixed seed -> 320 mixes, identical for every engine.
  * Engines: noisy input, RNNoise, DFN3 standard with libDF's default gating, DFN3 standard
    fixed, DFN3-LL, DFN3-LL + post-filter (Voice default), DFN3-LL + post-filter + Enhance.
    Each file starts from a pristine engine (voice-bench batch).
  * Metrics vs the clean reference (delay-compensated): PESQ-WB, ESTOI, SI-SDR, voiceprint
    similarity (WeSpeaker ResNet34), voice level change, noise reduction in pauses; and
    DNSMOS P.835 (no reference). 95 % bootstrap confidence intervals; paired Wilcoxon tests
    against the Voice default.

Usage: python -I tools/benchmark.py <project_dir> <work_dir> <dnsmos.onnx> <voiceprint.onnx> <pylib>
"""
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB = [os.path.abspath(a) for a in sys.argv[1:6]]
BENCH = os.path.join(PROJ, "target", "release", "voice-bench.exe")
DL = os.path.join(os.path.dirname(VOICEPRINT), "..")  # .../dl/bench
SR = 48000
SNRS = [0, 5, 10, 20]
ENGINES = {  # name: (bench args, delay samples, extra env)
    "noisy input": (None, 0, {}),
    "RNNoise": (["rnnoise"], 480, {}),
    "DFN3 std, fixed": (["dfn3", "0"], 1440, {}),
    "DFN3-LL + post-filter": (["dfn3ll", "0.02"], 480, {}),
    "DFN3-LL, no rumble filter": (["dfn3ll", "0"], 480, {"HPF_HZ": "0"}),
    "Voice (DFN3-LL)": (["dfn3ll", "0"], 480, {}),
    "Voice + Enhance": (["dfn3ll", "0"], 480, {"ENHANCE": "1"}),
}
REF = "Voice (DFN3-LL)"


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s)


# ------------------------------------------------------------------ test set
def load(path, sr_out=SR):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != sr_out:
        from math import gcd
        g = gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g).astype(np.float32)
    return x


def active_level(x, n=480):
    k = len(x) // n
    e = np.mean(x[:k * n].reshape(k, n) ** 2, axis=1)
    act = e > e.max() * 1e-4  # within 40 dB of the loudest frame (P.56-like)
    return np.mean(e[act]), act


def build_set():
    sys.path.insert(0, os.path.join(PROJ, "tools"))
    src = open(os.path.join(PROJ, "tools", "eval.py"), encoding="utf-8").read().split("# ---------- metrics")[0]
    g = {"__name__": "evalsrc"}
    exec(src.replace("PROJ = os.path.abspath(sys.argv[1])", "PROJ = r'%s'" % PROJ)
            .replace("DNSMOS = sys.argv[2]", "DNSMOS = None"), g)
    rng = np.random.default_rng(2026)
    g["rng"] = rng
    n10 = SR * 10
    unseen = {
        "your keyboard+room (USB mic)": load(os.path.join(PROJ, "test-audio/voice_test/Microphone__USB_PnP.wav")),
        "your keyboard+room (Zeb headset)": load(os.path.join(PROJ, "test-audio/voice_test3/Microphone__Zeb_SoundMX_.wav")),
        "synthetic typing": g["keyboard"](n10 * 3),
        "synthetic fan + 50 Hz hum": g["fan_hum"](n10 * 3),
    }
    esc_dir = os.path.join(DL, "esc")
    public = {f.split("__")[0] + " / " + f.split("__")[1][:-4]: load(os.path.join(esc_dir, f)) for f in sorted(os.listdir(esc_dir))}
    clean_dir = os.path.join(DL, "clean")
    cleans = sorted(os.listdir(clean_dir))
    os.makedirs(os.path.join(WORK, "mix"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "clean"), exist_ok=True)
    items = []
    for set_name, noises in [("A never-seen noise", unseen), ("B public noise (ESC-50)", public)]:
        names = list(noises)
        random.Random(7).shuffle(names)
        for ci, cf in enumerate(cleans):
            c = load(os.path.join(clean_dir, cf))[:n10]
            cp, _ = active_level(c)
            cpath = os.path.join(WORK, "clean", cf)
            if not os.path.exists(cpath):
                sf.write(cpath, c, SR, subtype="FLOAT")
            for si, snr in enumerate(SNRS):
                # Balanced: every noise appears at every SNR (set A: (clip + snr) mod 4;
                # set B: shifted by 40 per SNR over 60 clips -> each clip at 2-3 different SNRs).
                nn = names[(ci + si) % len(names)] if len(names) <= len(SNRS) else names[(ci + 40 * si) % len(names)]
                nz = noises[nn]
                if len(nz) < len(c):
                    nz = np.tile(nz, len(c) // len(nz) + 1)
                off = int(rng.integers(0, len(nz) - len(c) + 1))
                nz = nz[off:off + len(c)]
                npow = np.mean(nz ** 2) + 1e-20
                gn = np.sqrt(cp / (npow * 10 ** (snr / 10)))
                y = c + gn * nz
                peak = np.max(np.abs(y))
                sc = 0.89 / peak if peak > 0.89 else 1.0
                mid = f"{slug(set_name[:1])}_{ci:02d}_snr{snr}"
                mpath = os.path.join(WORK, "mix", mid + ".wav")
                sf.write(mpath, (y * sc).astype(np.float32), SR, subtype="FLOAT")
                items.append({"id": mid, "set": set_name, "snr": snr, "noise": nn, "clean": cpath,
                              "scale": float(sc), "mix": mpath, "noise_only_gain": float(gn * sc)})
    json.dump(items, open(os.path.join(WORK, "items.json"), "w"), indent=1)
    return items


# ------------------------------------------------------------------ processing
def run_engine(args):
    name, items = args
    bench_args, _, env_extra = ENGINES[name]
    od = os.path.join(WORK, "out", slug(name))
    os.makedirs(od, exist_ok=True)
    if bench_args is None:
        return name
    man = os.path.join(WORK, f"manifest_{slug(name)}.tsv")
    with open(man, "w") as f:
        for it in items:
            f.write(f"{it['mix']}\t{os.path.join(od, it['id'] + '.wav')}\n")
    env = dict(os.environ)
    for k in ("DF_THRESH", "ENHANCE", "HPF_HZ"):
        env.pop(k, None)
    env.update(env_extra)
    subprocess.run([BENCH, "batch", man] + bench_args, check=True, capture_output=True, env=env)
    return name


# ------------------------------------------------------------------ metrics
_DN = None


def metrics(task):
    global _DN
    sys.path.insert(0, PYLIB)
    sys.path.insert(0, os.path.join(PROJ, "tools"))
    from pesq import pesq
    from pystoi import stoi
    import onnxruntime as ort
    import speaker_id as sid
    name, it = task
    _, delay, _ = ENGINES[name]
    clean = sf.read(it["clean"], dtype="float32")[0] * it["scale"]
    if name == "noisy input":
        out = sf.read(it["mix"], dtype="float32")[0]
    else:
        out = sf.read(os.path.join(WORK, "out", slug(name), it["id"] + ".wav"), dtype="float32")[0]
        out = np.concatenate([out[delay:], np.zeros(delay, np.float32)])
    n = min(len(clean), len(out))
    clean, out = clean[:n], out[:n]
    mix = sf.read(it["mix"], dtype="float32")[0][:n]
    c16, o16 = resample_poly(clean, 1, 3), resample_poly(out, 1, 3)
    r = {"engine": name, "id": it["id"], "set": it["set"], "snr": it["snr"], "noise": it["noise"]}
    try:
        r["PESQ"] = float(pesq(16000, c16, o16, "wb"))
    except Exception:
        r["PESQ"] = float("nan")
    r["ESTOI"] = float(stoi(c16, o16, 16000, extended=True))
    cc = clean - clean.mean()
    oo = out - out.mean()
    a = np.dot(oo, cc) / (np.dot(cc, cc) + 1e-12)
    r["SI-SDR"] = float(10 * np.log10(np.sum((a * cc) ** 2) / (np.sum((oo - a * cc) ** 2) + 1e-12)))
    r["voiceprint"] = sid.similarity(clean, out, SR, VOICEPRINT)
    k = n // 480
    ce = np.mean(clean[:k * 480].reshape(k, 480) ** 2, 1)
    oe = np.mean(out[:k * 480].reshape(k, 480) ** 2, 1)
    ne = np.mean((mix - clean)[:k * 480].reshape(k, 480) ** 2, 1)  # the noise that was added
    act = ce > ce.max() * 10 ** -3.5
    pause = ce < ce.max() * 10 ** -5.5
    r["voice level dB"] = float(10 * np.log10(np.mean(oe[act]) / np.mean(ce[act])))
    r["noise reduction dB"] = float(10 * np.log10((np.mean(oe[pause]) + 1e-15) / (np.mean(ne[pause]) + 1e-15))) if pause.sum() > 10 else float("nan")
    if _DN is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        _DN = ort.InferenceSession(DNSMOS, so, providers=["CPUExecutionProvider"])
    x = o16.astype(np.float32)
    L = int(9.01 * 16000)
    while len(x) < L:
        x = np.append(x, x)
    sig, bak, ovr = _DN.run(None, {"input_1": x[None, :L]})[0][0]
    r["DNSMOS SIG"] = float(np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig))
    r["DNSMOS BAK"] = float(np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak))
    r["DNSMOS OVRL"] = float(np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr))
    return r


if __name__ == "__main__":
    items_path = os.path.join(WORK, "items.json")
    items = json.load(open(items_path)) if os.path.exists(items_path) else build_set()
    print(f"{len(items)} mixes", flush=True)
    todo = [n for n in ENGINES if ENGINES[n][0] is not None]
    with Pool(len(todo)) as p:
        for done in p.imap_unordered(run_engine, [(n, items) for n in todo]):
            print("processed:", done, flush=True)
    tasks = [(n, it) for n in ENGINES for it in items]
    rows = []
    with Pool(6) as p:
        for i, r in enumerate(p.imap_unordered(metrics, tasks, chunksize=8)):
            rows.append(r)
            if i % 200 == 0:
                print(f"metrics {i}/{len(tasks)}", flush=True)
    json.dump(rows, open(os.path.join(WORK, "results.json"), "w"))
    print("done", flush=True)
