"""Black-box test of a rival noise suppressor (Voicemod, SteelSeries Sonar, ...).

The rival app must use "CABLE Output (VB-Audio Virtual Cable)" as its microphone. This script
plays a fixed, balanced 40-mix subset of the blind benchmark into the cable in real time,
records the rival's virtual microphone, aligns each clip by cross-correlation with the clean
reference, and scores it with the same metric code as every other engine.

Usage:
  python -I tools/blackbox_rival.py <project> <work_dir> <dnsmos> <voiceprint> <pylib> "<rival name>" "<record device part>"
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import sounddevice as sd
import soundfile as sf

PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB = [os.path.abspath(a) for a in sys.argv[1:6]]
RIVAL, REC_DEV = sys.argv[6], sys.argv[7]
sys.path.insert(0, os.path.join(PROJ, "tools"))
import bench_metrics as bm  # noqa: E402

SR = 48000
GAP = SR  # 1 s silence between clips
LEAD = 3 * SR


def subset(items):
    """5 clips per SNR per set, spread over different speakers -> 40 mixes."""
    out = []
    for set_prefix in ("A", "B"):
        for snr in (0, 5, 10, 20):
            pool = [it for it in items if it["set"].startswith(set_prefix) and it["snr"] == snr]
            out += pool[::8][:5]
    return out


def wasapi_device(part, kind):
    ha = [i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]][0]
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == ha and part.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i, d
    raise SystemExit(f"device not found: {part} ({kind})")


def play_and_record(stream_audio):
    oi, od = wasapi_device("Speakers (VB-Audio Virtual Cable)", "output")
    ii, idev = wasapi_device(REC_DEV, "input")
    och, ich = od["max_output_channels"], idev["max_input_channels"]
    rec, pos = [], [0]
    done = [False]

    def out_cb(outdata, frames, t, st):
        a = stream_audio[pos[0]:pos[0] + frames]
        outdata[:] = 0
        outdata[:len(a), :] = a[:, None]
        pos[0] += frames
        if pos[0] >= len(stream_audio):
            done[0] = True

    def in_cb(indata, frames, t, st):
        rec.append(indata.mean(axis=1).copy())

    with sd.InputStream(device=ii, channels=ich, samplerate=SR, dtype="float32", callback=in_cb), \
            sd.OutputStream(device=oi, channels=och, samplerate=SR, dtype="float32", callback=out_cb):
        while not done[0]:
            time.sleep(0.2)
        time.sleep(2.0)
    return np.concatenate(rec)


def align(seg, ref, max_lag):
    """Lag (samples) of `seg` relative to `ref`, by FFT cross-correlation."""
    n = len(ref) + len(seg)
    nf = 1 << int(np.ceil(np.log2(n)))
    c = np.fft.irfft(np.fft.rfft(seg, nf) * np.conj(np.fft.rfft(ref, nf)), nf)
    lags = np.concatenate([c[:max_lag], c[-max_lag:]])
    k = int(np.argmax(lags))
    return k if k < max_lag else k - 2 * max_lag


def metric(task):
    bm.configure(PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, {RIVAL: (["py"], 0, {})})
    return bm.metrics(task)


if __name__ == "__main__":
    if os.environ.get("ITEMS_FILE"):  # explicit item list (e.g. the quieter-input variant)
        items = json.load(open(os.environ["ITEMS_FILE"]))
    else:
        items = subset(json.load(open(os.path.join(WORK, "items.json"))))
    if len(sys.argv) > 8:  # quick run on the first N clips (harness calibration)
        items = items[:int(sys.argv[8])]
    mixes = [sf.read(it["mix"], dtype="float32")[0] for it in items]
    parts, offsets, t = [np.zeros(LEAD, np.float32)], [], LEAD
    for m in mixes:
        offsets.append(t)
        parts += [m, np.zeros(GAP, np.float32)]
        t += len(m) + GAP
    stream = np.concatenate(parts)
    print(f"{RIVAL}: playing {len(items)} mixes ({len(stream) / SR / 60:.1f} min) into VB-CABLE, recording '{REC_DEV}'", flush=True)
    rec = play_and_record(stream)
    od = os.path.join(WORK, "out", bm.slug(RIVAL))
    os.makedirs(od, exist_ok=True)
    sf.write(os.path.join(od, "_full_recording.wav"), rec, SR, subtype="FLOAT")
    # Global latency from the first clip (search up to 1 s), then per-clip refinement (±150 ms).
    lat = []
    for it, off, m in zip(items, offsets, mixes):
        clean = sf.read(it["clean"], dtype="float32")[0] * it["scale"]
        guess = off + (int(np.median(lat)) if lat else 0)
        lo = max(0, guess - SR)
        seg = rec[lo: guess + len(clean) + SR]
        k = align(seg, clean, min(len(seg) - 1, 2 * SR))
        start = lo + k
        lat.append(start - off)
        out = rec[start:start + len(clean)]
        if len(out) < len(clean):
            out = np.concatenate([out, np.zeros(len(clean) - len(out), np.float32)])
        sf.write(os.path.join(od, it["id"] + ".wav"), out.astype(np.float32), SR, subtype="FLOAT")
    lat_ms = np.array(lat) / SR * 1000
    print(f"{RIVAL}: measured delay through the app median {np.median(lat_ms):.1f} ms (min {lat_ms.min():.1f}, max {lat_ms.max():.1f})", flush=True)
    rows = []
    with Pool(6) as p:
        for r in p.imap_unordered(metric, [(RIVAL, it) for it in items]):
            rows.append(r)
    for r in rows:
        r["latency_ms"] = float(np.median(lat_ms))
    json.dump(rows, open(os.path.join(WORK, f"results_{bm.slug(RIVAL)}.json"), "w"))
    print("done", flush=True)
