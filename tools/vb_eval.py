"""Public benchmark: VoiceBank+DEMAND test set (Valentini et al., 824 clips, 2 unseen speakers).

Standard evaluation used in the speech-enhancement literature: outputs resampled to 16 kHz,
PESQ wide-band (ITU-T P.862.2), STOI, and the composite measures CSIG / CBAK / COVL of Hu & Loizou
(2008), computed with the same algorithm as the widely used composite.m / compute_metrics.py
ports (WSS + LLR with the lowest 95 % of frames, segmental SNR clipped to [-10, 35] dB, wide-band
PESQ inside the composites). SI-SDR is added. Validation: the unprocessed noisy files must
reproduce the published "Noisy" row (PESQ 1.97, CSIG 3.35, CBAK 2.44, COVL 2.63, STOI 0.92).

Usage:
  python -I tools/vb_eval.py run   <vb_dir> <work_dir> <project> <dpdfnet_dir>
  python -I tools/vb_eval.py score <vb_dir> <work_dir> <pylib> [engine ...]
<vb_dir> holds clean_testset_wav/ and noisy_testset_wav/ (48 kHz).
Everything runs at Windows idle priority so a live Voice is never disturbed.
"""
import ctypes
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.linalg import toeplitz
from scipy.signal import resample_poly

IDLE = 0x40  # IDLE_PRIORITY_CLASS


def idle():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), IDLE)


# name: (kind, args, delay samples @48k, env)
ENGINES = {
    "Noisy (unprocessed)": ("copy", None, 0, {}),
    "Voice (DFN3-LL, fixed)": ("bench", ["dfn3ll", "0"], 480, {"HPF_HZ": "0"}),
    "DFN3-LL, stock libDF gates": ("bench", ["dfn3ll", "0"], 480, {"HPF_HZ": "0", "DF_THRESH": "-10,30,20"}),
    "DFN3, Voice's fixed libDF": ("bench", ["dfn3", "0"], 1440, {"HPF_HZ": "0"}),
    "DFN3, stock libDF gates": ("bench", ["dfn3", "0"], 1440, {"HPF_HZ": "0", "DF_THRESH": "-10,30,20"}),
    "RNNoise": ("bench", ["rnnoise"], 480, {}),
    "DPDFNet-2 48k": ("dpdfnet", "dpdfnet2_48khz_hr", 0, {}),
    "DPDFNet-8 48k": ("dpdfnet", "dpdfnet8_48khz_hr", 0, {}),
}
# Candidate models through Voice's real engine: VB_CANDIDATES="name=model.tar.gz;name2=other.tar.gz"
for _spec in filter(None, os.environ.get("VB_CANDIDATES", "").split(";")):
    _n, _p = _spec.split("=", 1)
    ENGINES[_n] = ("bench", ["dfn3ll", "0"], 480, {"HPF_HZ": "0", "VOICE_MODEL_FILE": os.path.abspath(_p)})


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def files(vb):
    return sorted(f for f in os.listdir(os.path.join(vb, "noisy_testset_wav")) if f.endswith(".wav"))


# ------------------------------------------------------------------------------------- run
def run_dpdfnet(job):
    idle()
    proj, onnx, todo = job
    sys.path.insert(0, os.path.join(proj, "tools"))
    from dpdfnet_runner import DPDFNet
    base = DPDFNet(onnx)
    for inp, outp in todo:
        d = DPDFNet.__new__(DPDFNet)
        d.__dict__.update(base.__dict__)
        d.frame_ms = []
        sf.write(outp, d.process(sf.read(inp, dtype="float32")[0]), 48000, subtype="FLOAT")
    return len(todo)


def run(vb, work, proj, dpd):
    idle()
    names = files(vb)
    bench = os.path.join(proj, "target", "release", "voice-bench.exe")
    procs, dp_jobs = [], []
    for eng, (kind, args, _, env) in ENGINES.items():
        od = os.path.join(work, "out", slug(eng))
        os.makedirs(od, exist_ok=True)
        todo = [(os.path.join(vb, "noisy_testset_wav", f), os.path.join(od, f)) for f in names
                if not os.path.exists(os.path.join(od, f))]
        if not todo or kind == "copy":
            continue
        if kind == "bench":
            e = {k: v for k, v in os.environ.items() if k not in ("DF_THRESH", "ENHANCE", "HPF_HZ", "PAUSE_FLOOR", "DF_LSNR")}
            e.update(env)
            for k in range(3):
                man = os.path.join(work, f"manifest_{slug(eng)}_{k}.tsv")
                open(man, "w").write("".join(f"{a}\t{b}\n" for a, b in todo[k::3]))
                procs.append(subprocess.Popen([bench, "batch", man] + args, env=e, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, creationflags=IDLE))
        else:
            for k in range(4):
                dp_jobs.append((proj, os.path.join(dpd, args + ".onnx"), todo[k::4]))
    if dp_jobs:
        with Pool(len(dp_jobs)) as p:
            print("DPDFNet files:", sum(p.map(run_dpdfnet, dp_jobs)), flush=True)
    for p in procs:
        p.wait()
    print("all engines done", flush=True)


# ----------------------------------------------------------------------- composite measures
def _frames(x, win, skip, n):
    idx = np.arange(win)[None, :] + skip * np.arange(n)[:, None]
    return x[idx]


def wss(clean, proc, fs):
    win = round(30 * fs / 1000)
    skip = math.floor(win / 4)
    max_freq = fs / 2
    num_crit = 25
    n_fft = int(2 ** math.ceil(math.log2(2 * win)))
    half = n_fft // 2
    kmax, klocmax = 20.0, 1.0
    cent = np.array([50.0, 120, 190, 260, 330, 400, 470, 540, 617.372, 703.378, 798.717, 904.128, 1020.38,
                     1148.30, 1288.72, 1442.54, 1610.70, 1794.16, 1993.93, 2211.08, 2446.71, 2701.97, 2978.04,
                     3276.17, 3597.63])
    bw = np.array([70.0, 70, 70, 70, 70, 70, 70, 77.3724, 86.0056, 95.3398, 105.411, 116.256, 127.914, 140.423,
                   153.823, 168.154, 183.457, 199.776, 217.153, 235.631, 255.255, 276.072, 298.126, 321.465,
                   346.136])
    min_factor = math.exp(-30.0 / (2.0 * 2.303))
    j = np.arange(half)
    crit = np.empty((num_crit, half))
    for i in range(num_crit):
        f0 = cent[i] / max_freq * half
        b = bw[i] / max_freq * half
        norm = np.log(bw[0]) - np.log(bw[i])
        c = np.exp(-11 * np.square((j - np.floor(f0)) / b) + norm)
        crit[i] = np.where(c > min_factor, c, 0)
    n = int(len(clean) / skip - win / skip)
    w = 0.5 * (1 - np.cos(2 * math.pi * np.arange(1, win + 1) / (win + 1)))

    def band_db(x):
        f = _frames(x, win, skip, n) * w
        spec = np.abs(np.fft.fft(f, n_fft, axis=1)[:, :half]) ** 2
        return 10 * np.log10(np.maximum(spec @ crit.T, 1e-10))

    ec, ep = band_db(clean), band_db(proc)
    sc, sp = np.diff(ec, axis=1), np.diff(ep, axis=1)

    def loc_peak(e, s):
        out = np.empty((n, num_crit - 1))
        for t in range(n):
            st = s[t]
            for i in range(num_crit - 1):
                k = i
                if st[i] > 0:
                    while k < num_crit - 1 and st[k] > 0:
                        k += 1
                    out[t, i] = e[t, k - 1]
                else:
                    while k >= 0 and st[k] <= 0:
                        k -= 1
                    out[t, i] = e[t, k + 1]
        return out

    pc, pp = loc_peak(ec, sc), loc_peak(ep, sp)
    wc = kmax / (kmax + ec.max(axis=1, keepdims=True) - ec[:, :-1]) * (klocmax / (klocmax + pc - ec[:, :-1]))
    wp = kmax / (kmax + ep.max(axis=1, keepdims=True) - ep[:, :-1]) * (klocmax / (klocmax + pp - ep[:, :-1]))
    wt = (wc + wp) / 2
    return np.sum(wt * (sc - sp) ** 2, axis=1) / np.sum(wt, axis=1)


def _lpc(frame, p):
    n = len(frame)
    r = np.array([np.dot(frame[: n - k], frame[k:]) for k in range(p + 1)])
    a = np.ones(p)
    a_past = np.empty(p)
    rc = np.empty(p)
    e = np.empty(p + 1)
    e[0] = r[0]
    for i in range(p):
        a_past[:i] = a[:i]
        s = np.dot(a_past[:i], r[i:0:-1])
        rc[i] = (r[i + 1] - s) / e[i]
        a[i] = rc[i]
        if i > 0:
            a[:i] = a_past[:i] - a_past[i - 1::-1] * rc[i]
        e[i + 1] = (1 - rc[i] * rc[i]) * e[i]
    return r, np.concatenate(([1.0], -a))


def llr(clean, proc, fs):
    win = round(30 * fs / 1000)
    skip = math.floor(win / 4)
    p = 10 if fs < 10000 else 16
    n = int((len(clean) - win) / skip)
    w = 0.5 * (1 - np.cos(2 * math.pi * np.arange(1, win + 1) / (win + 1)))
    out = np.empty(n)
    for t in range(n):
        rc, ac = _lpc(clean[t * skip: t * skip + win] * w, p)
        _, ap = _lpc(proc[t * skip: t * skip + win] * w, p)
        tr = toeplitz(rc)
        with np.errstate(all="ignore"):
            out[t] = np.log((ap @ tr @ ap) / (ac @ tr @ ac))
    return out


def segsnr(clean, proc, fs):
    win = round(30 * fs / 1000)
    skip = math.floor(win / 4)
    n = int(len(clean) / skip - win / skip)
    w = 0.5 * (1 - np.cos(2 * math.pi * np.arange(1, win + 1) / (win + 1)))
    fc, fp = _frames(clean, win, skip, n) * w, _frames(proc, win, skip, n) * w
    eps = np.spacing(1)
    s = 10 * np.log10(np.sum(fc ** 2, 1) / (np.sum((fc - fp) ** 2, 1) + eps) + eps)
    return np.clip(s, -10, 35)


def score_file(task):
    eng, clean_path, out_path, delay, pylib = task
    sys.path.insert(0, pylib)
    from pesq import pesq
    from pystoi import stoi
    c48 = sf.read(clean_path, dtype="float64")[0]
    y48 = sf.read(out_path, dtype="float64")[0][delay:]
    y48 = np.concatenate([y48, np.zeros(max(0, len(c48) - len(y48)))])[: len(c48)]
    c, y = resample_poly(c48, 1, 3), resample_poly(y48, 1, 3)
    fs = 16000
    pq = pesq(fs, c, y, "wb")
    a = 0.95
    ws = np.sort(wss(c, y, fs))
    ws = np.mean(ws[: round(len(ws) * a)])
    ll = np.sort(llr(c, y, fs))
    ll = ll[np.isfinite(ll)]
    ll = np.mean(ll[: round(len(ll) * a)])
    ss = np.mean(segsnr(c, y, fs))
    csig = np.clip(3.093 - 1.029 * ll + 0.603 * pq - 0.009 * ws, 1, 5)
    cbak = np.clip(1.634 + 0.478 * pq - 0.007 * ws + 0.063 * ss, 1, 5)
    covl = np.clip(1.594 + 0.805 * pq - 0.512 * ll - 0.007 * ws, 1, 5)
    alpha = np.dot(y48, c48) / np.dot(c48, c48)
    sisdr = 10 * np.log10(np.sum((alpha * c48) ** 2) / np.sum((y48 - alpha * c48) ** 2))
    return {"engine": eng, "file": os.path.basename(clean_path), "PESQ": pq, "CSIG": csig, "CBAK": cbak,
            "COVL": covl, "STOI": stoi(c, y, fs, extended=False), "SSNR": ss, "SI-SDR": sisdr}


def score(vb, work, pylib, only):
    idle()
    names = files(vb)
    tasks = []
    for eng, (kind, _, delay, _) in ENGINES.items():
        if only and eng not in only:
            continue
        od = os.path.join(vb, "noisy_testset_wav") if kind == "copy" else os.path.join(work, "out", slug(eng))
        tasks += [(eng, os.path.join(vb, "clean_testset_wav", f), os.path.join(od, f), delay, pylib) for f in names]
    rows = []
    with Pool(4, initializer=idle) as p:
        for i, r in enumerate(p.imap_unordered(score_file, tasks, chunksize=16)):
            rows.append(r)
            if (i + 1) % 1000 == 0:
                print(f"scored {i + 1}/{len(tasks)}", flush=True)
    path = os.path.join(work, "vb_results.json")
    old = [r for r in json.load(open(path)) if r["engine"] not in {r["engine"] for r in rows}] if os.path.exists(path) else []
    json.dump(old + rows, open(path, "w"))
    report(old + rows)


def report(rows):
    keys = ["PESQ", "CSIG", "CBAK", "COVL", "STOI", "SI-SDR"]
    print("| Engine | n | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 2) + "|")
    for eng in ENGINES:
        r = [x for x in rows if x["engine"] == eng]
        if r:
            print(f"| {eng} | {len(r)} | " + " | ".join(f"{np.mean([x[k] for x in r]):.3f}" for k in keys) + " |")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(*sys.argv[2:6])
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4], set(sys.argv[5:]))
    elif cmd == "report":
        report(json.load(open(os.path.join(sys.argv[2], "vb_results.json"))))
