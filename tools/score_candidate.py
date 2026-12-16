"""Score a candidate model file on the blind benchmark mixes, through Voice's real engine
(voice-bench with VOICE_MODEL_FILE), and compare it pair-by-pair with the shipped Voice.

Usage:
  python -I tools/score_candidate.py <project> <work_dir> <dnsmos> <voiceprint> <pylib> "<name>" <model.tar.gz>
Runs at Windows idle priority (safe while Voice is live).
"""
import ctypes
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

PROJ, WORK, DNSMOS, VP, PYLIB = [os.path.abspath(a) for a in sys.argv[1:6]]
NAME, MODEL = sys.argv[6], os.path.abspath(sys.argv[7])
REF = os.environ.get("REF_ENGINE", "DFN3-LL, no rumble filter")  # = Voice as shipped
ITEMS = os.environ.get("ITEMS_FILE", "")  # default: <work>/items.json
REF_FILE = os.environ.get("REF_FILE", "")  # default: <work>/results.json
sys.path.insert(0, os.path.join(PROJ, "tools"))
import bench_metrics as bm  # noqa: E402

E = {NAME: (["dfn3ll", "0"], 480, {})}


def idle():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def metric(task):
    bm.configure(PROJ, WORK, DNSMOS, VP, PYLIB, E)
    return bm.metrics(task)


if __name__ == "__main__":
    idle()
    items = json.load(open(ITEMS or os.path.join(WORK, "items.json")))
    od = os.path.join(WORK, "out", bm.slug(NAME))
    os.makedirs(od, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("DF_THRESH", "ENHANCE", "PAUSE_FLOOR", "DF_LSNR")}
    env.update(HPF_HZ="0", VOICE_MODEL_FILE=MODEL)
    procs = []
    for k in range(3):
        man = os.path.join(WORK, f"manifest_{bm.slug(NAME)}_{k}.tsv")
        open(man, "w").write("".join(f"{it['mix']}\t{od}/{it['id']}.wav\n" for it in items[k::3]))
        procs.append(subprocess.Popen([os.path.join(PROJ, "target/release/voice-bench.exe"), "batch", man, "dfn3ll", "0"],
                                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=0x40))
    for p in procs:
        err = p.communicate()[1]
        assert p.returncode == 0, err.decode(errors="replace")[-2000:]
    with Pool(4, initializer=idle) as p:
        rows = p.map(metric, [(NAME, it) for it in items], chunksize=8)
    json.dump(rows, open(os.path.join(WORK, f"results_{bm.slug(NAME)}.json"), "w"))
    ref = {r["id"]: r for r in json.load(open(REF_FILE or os.path.join(WORK, "results.json"))) if r["engine"] == REF}
    new = {r["id"]: r for r in rows}
    ids = sorted(set(ref) & set(new))
    print(f"{len(ids)} paired mixes: {NAME} vs Voice as shipped")
    for k in ["PESQ", "ESTOI", "SI-SDR", "DNSMOS OVRL", "DNSMOS SIG", "DNSMOS BAK", "voiceprint", "noise reduction dB"]:
        a = np.array([ref[i][k] for i in ids], float)
        b = np.array([new[i][k] for i in ids], float)
        ok = np.isfinite(a) & np.isfinite(b)
        p = wilcoxon(a[ok], b[ok]).pvalue if np.any(a[ok] != b[ok]) else 1.0
        print(f"  {k:20s} shipped {np.mean(a[ok]):7.3f} | new {np.mean(b[ok]):7.3f} | diff {np.mean(b[ok] - a[ok]):+.3f} (p={p:.1e})")
    for s in ("A", "B"):
        sub = [i for i in ids if ref[i]["set"].startswith(s)]
        print(f"  set {s} PESQ shipped {np.mean([ref[i]['PESQ'] for i in sub]):.3f} -> new {np.mean([new[i]['PESQ'] for i in sub]):.3f}; "
              f"noise in pauses {np.mean([ref[i]['noise reduction dB'] for i in sub]):.1f} -> {np.mean([new[i]['noise reduction dB'] for i in sub]):.1f} dB")
    sip = [i for i in ids if ref[i]["noise"].startswith("drinking")]
    print("  sipping mixes, noise in pauses:", [f"{ref[i]['noise reduction dB']:.1f}->{new[i]['noise reduction dB']:.1f}" for i in sip])
