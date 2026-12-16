"""Metric computation shared by the benchmark scripts (copied from tools/benchmark.py)."""
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 48000
PROJ = WORK = DNSMOS = VOICEPRINT = PYLIB = None
ENGINES = {}


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def configure(proj, work, dnsmos, voiceprint, pylib, engines):
    global PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, ENGINES
    PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, ENGINES = proj, work, dnsmos, voiceprint, pylib, engines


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


