"""Full re-test of a candidate model against Voice as shipped: every offline test Voice has been through.

  1. Blind benchmark, 320 mixes (PESQ, ESTOI, SI-SDR, DNSMOS, voiceprint, noise in pauses), paired tests
  2. Quiet-input set (40 mixes at -15 dB, like the Zeb mic at 32 %)
  3. Word starts after pauses (tools/onset_check.py)
  4. The slurp clip (B_16_snr20, 8.30-8.40 s) and all sipping mixes
  5. Public benchmark VoiceBank+DEMAND (PESQ, CSIG, CBAK, COVL, STOI, SI-SDR), paired tests
  6. Your own recordings (USB mic, Zeb headset, quiet room): DNSMOS, voiceprint, levels, difference
  7. CPU per 10 ms frame through Voice's engine
Everything runs at Windows idle priority. Live checks (real-time delay, dropouts) are done after install.

Usage: python -I tools/run_all_tests.py <scratch_dir> "<candidate name>" <model.tar.gz>
"""
import ctypes
import json
import os
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.stats import wilcoxon

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR, NAME, MODEL = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3])
W, VBW, VB = os.path.join(SCR, "benchwork2"), os.path.join(SCR, "vbwork"), os.path.join(SCR, "dl", "vbdemand")
DNSMOS = os.path.join(SCR, "dl", "dnsmos", "sig_bak_ovr.onnx")
VP = os.path.join(SCR, "dl", "bench", "model", "voxceleb_resnet34_LM.onnx")
PYLIB = os.path.join(SCR, "pylib")
BENCH = os.path.join(PROJ, "target", "release", "voice-bench.exe")
PY = sys.executable
slug = lambda s: "".join(c if c.isalnum() else "_" for c in s)
report = [f"# Full re-test: {NAME}\n", f"Model: `{os.path.basename(MODEL)}`; reference: Voice as shipped.\n"]


def idle():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def run(args, env=None, title=""):
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(args, env=e, capture_output=True, text=True, creationflags=0x40)
    out = r.stdout.strip()
    if r.returncode != 0:
        out += "\nERROR:\n" + r.stderr[-3000:]
    print(f"\n## {title}\n{out}", flush=True)
    report.append(f"\n## {title}\n```\n{out}\n```\n")
    return out


def section(title, text):
    print(f"\n## {title}\n{text}", flush=True)
    report.append(f"\n## {title}\n```\n{text}\n```\n")


def db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-15)


if __name__ == "__main__":
    idle()
    common = [PY, "-I", os.path.join(PROJ, "tools", "score_candidate.py"), PROJ, W, DNSMOS, VP, PYLIB]
    # 1. blind benchmark
    run(common + [NAME, MODEL], title="1. Blind benchmark, 320 mixes (paired vs shipped)")
    # 2. quiet input
    run(common + [NAME + " (quiet input)", MODEL],
        env={"ITEMS_FILE": os.path.join(W, "items_quiet.json"), "REF_FILE": os.path.join(W, "results_voice_quiet.json"),
             "REF_ENGINE": "Voice (quiet input)"}, title="2. Quiet-input set, 40 mixes (paired vs shipped)")
    # 3. word starts
    run([PY, "-I", os.path.join(PROJ, "tools", "onset_check.py"), W,
         f"Voice as shipped={W}/out/DFN3_LL__no_rumble_filter=480", f"{NAME}={W}/out/{slug(NAME)}=480",
         f"DPDFNet-8 (reference)={W}/out/DPDFNet_8_48k__2025_=0"], title="3. Word starts after pauses")
    # 4. the slurp
    it = [x for x in json.load(open(os.path.join(W, "items.json"))) if x["id"] == "B_16_snr20"][0]
    mix = sf.read(it["mix"], dtype="float32")[0]
    s = slice(int(8.30 * 48000), int(8.40 * 48000))
    lines = [f"input slurp level {db(mix[s]):.1f} dB"]
    for nm, d in (("Voice as shipped", "DFN3_LL__no_rumble_filter"), (NAME, slug(NAME))):
        y = sf.read(os.path.join(W, "out", d, "B_16_snr20.wav"), dtype="float32")[0][480:]
        lines.append(f"{nm}: slurp {db(y[s]):.1f} dB ({db(y[s]) - db(mix[s]):+.1f} dB vs input)")
    section("4. The slurp clip (B_16_snr20, 8.30-8.40 s)", "\n".join(lines))
    # 5. public benchmark
    env = {"VB_CANDIDATES": f"{NAME}={MODEL}"}
    run([PY, "-I", os.path.join(PROJ, "tools", "vb_eval.py"), "run", VB, VBW, PROJ, os.path.join(SCR, "dl", "dpdfnet")],
        env=env, title="5a. VoiceBank+DEMAND processing")
    run([PY, "-I", os.path.join(PROJ, "tools", "vb_eval.py"), "score", VB, VBW, PYLIB, NAME], env=env,
        title="5b. VoiceBank+DEMAND scores (whole table)")
    rows = json.load(open(os.path.join(VBW, "vb_results.json")))
    ref = {r["file"]: r for r in rows if r["engine"] == "Voice (DFN3-LL, fixed)"}
    new = {r["file"]: r for r in rows if r["engine"] == NAME}
    ids = sorted(set(ref) & set(new))
    lines = [f"{len(ids)} paired clips"]
    for k in ["PESQ", "CSIG", "CBAK", "COVL", "STOI", "SI-SDR"]:
        a, b = np.array([ref[i][k] for i in ids]), np.array([new[i][k] for i in ids])
        lines.append(f"{k:6s} shipped {a.mean():.3f} | new {b.mean():.3f} | diff {np.mean(b - a):+.3f} "
                     f"(p={wilcoxon(a, b).pvalue:.1e}, new better on {(b > a).sum()}/{len(ids)})")
    section("5c. VoiceBank+DEMAND, paired vs shipped", "\n".join(lines))
    # 6. own recordings + 7. CPU
    sys.path.insert(0, os.path.join(PROJ, "tools"))
    sys.path.insert(0, PYLIB)
    import onnxruntime as ort
    import speaker_id as sid
    dn = ort.InferenceSession(DNSMOS, providers=["CPUExecutionProvider"])

    def dnsmos(x48):
        x = resample_poly(x48, 1, 3).astype(np.float32)
        L = int(9.01 * 16000)
        while len(x) < L:
            x = np.append(x, x)
        out = [dn.run(None, {"input_1": x[i: i + L][None]})[0][0] for i in range(0, len(x) - L + 1, L)]
        sig, bak, ovr = np.mean(out, 0)
        return (np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig), np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak),
                np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr))

    od = os.path.join(SCR, "own_voice")
    os.makedirs(od, exist_ok=True)
    lines, cpu = [], []
    samples = sorted(f for f in os.listdir(os.path.join(PROJ, "before-after-samples")) if re.match(r"[128] .* - A ", f))
    for f in samples:
        raw = sf.read(os.path.join(PROJ, "before-after-samples", f), dtype="float32")[0]
        if raw.ndim > 1:
            raw = raw.mean(1)
        outs = {}
        for nm, extra in (("shipped", {}), ("new", {"VOICE_MODEL_FILE": MODEL})):
            p = os.path.join(od, f"{nm}__{f}")
            e = {k: v for k, v in os.environ.items() if k not in ("DF_THRESH", "ENHANCE", "PAUSE_FLOOR")}
            e.update(HPF_HZ="0", **extra)
            r = subprocess.run([BENCH, "process", os.path.join(PROJ, "before-after-samples", f), p, "dfn3ll"], env=e,
                               capture_output=True, text=True, creationflags=0x40)
            m = re.search(r"mean ([\d.]+) ms, p99 ([\d.]+) ms", r.stdout + r.stderr)
            if m:
                cpu.append(f"{nm:8s} {f[:40]:40s} mean {m.group(1)} ms, p99 {m.group(2)} ms per 10 ms frame")
            y = sf.read(p, dtype="float32")[0][480:]
            outs[nm] = y[: len(raw)]
        n = min(len(raw), *(len(v) for v in outs.values()))
        e = np.array([db(raw[i: i + 480]) for i in range(0, n - 480, 480)])
        sp, qu = e > e.max() - 30, e < e.max() - 45
        frames = lambda y, mask: np.concatenate([y[i * 480:(i + 1) * 480] for i in np.where(mask)[0]]) if mask.any() else np.zeros(1)
        lines.append(f"{f}")
        for nm, y in outs.items():
            s_, b_, o_ = dnsmos(y[:n])
            lines.append(f"  {nm:8s} DNSMOS SIG {s_:.2f} BAK {b_:.2f} OVRL {o_:.2f} | voiceprint vs raw "
                         f"{sid.similarity(raw[:n], y[:n], 48000, VP):.3f} | speech {db(frames(y, sp)) - db(frames(raw, sp)):+.2f} dB | "
                         f"quiet parts {db(frames(y, qu)) - db(frames(raw, qu)):+.1f} dB")
        d = outs["new"][:n] - outs["shipped"][:n]
        lines.append(f"  new vs shipped: difference {db(d) - db(outs['shipped'][:n]):+.1f} dB relative to the signal; "
                     f"voiceprint(new, shipped) {sid.similarity(outs['shipped'][:n], outs['new'][:n], 48000, VP):.3f}")
    section("6. Your own recordings", "\n".join(lines))
    section("7. CPU per 10 ms frame (Voice's engine)", "\n".join(cpu))
    outp = os.path.join(PROJ, "test-audio", "finetune", slug(NAME) + "_report.md")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    open(outp, "w", encoding="utf-8").write("".join(report))
    print("\nreport ->", outp)
