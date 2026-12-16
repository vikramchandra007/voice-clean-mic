"""Adds rival engines (DPDFNet) to the same 320 blind-benchmark mixes and scores them with the
identical metric code. Usage:
  python -I tools/benchmark_rivals.py <project> <work_dir> <dnsmos.onnx> <voiceprint.onnx> <pylib> <dpdfnet_dir>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, DPD = [os.path.abspath(a) for a in sys.argv[1:7]]
sys.path.insert(0, os.path.join(PROJ, "tools"))
import bench_metrics as bm  # noqa: E402
from dpdfnet_runner import DPDFNet  # noqa: E402

RIVALS = {"DPDFNet-2 48k (2025)": "dpdfnet2_48khz_hr", "DPDFNet-8 48k (2025)": "dpdfnet8_48khz_hr"}
ENGINES = {name: (["py"], 0, {}) for name in RIVALS}  # outputs are written already aligned


def process(job):
    name, items = job
    d = DPDFNet(os.path.join(DPD, RIVALS[name] + ".onnx"))
    od = os.path.join(WORK, "out", bm.slug(name))
    os.makedirs(od, exist_ok=True)
    for it in items:
        p = os.path.join(od, it["id"] + ".wav")
        if os.path.exists(p):
            continue
        x = sf.read(it["mix"], dtype="float32")[0]
        d.frame_ms = []
        d_fresh = DPDFNet.__new__(DPDFNet)
        d_fresh.__dict__.update(d.__dict__)  # same session, fresh state per file (state lives in process())
        sf.write(p, d_fresh.process(x), 48000, subtype="FLOAT")
    return name, len(items)


def metric(task):
    bm.configure(PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, ENGINES)
    return bm.metrics(task)


if __name__ == "__main__":
    items = json.load(open(os.path.join(WORK, "items.json")))
    jobs = []
    for name in RIVALS:
        for k in range(3):  # 3 workers per model
            jobs.append((name, items[k::3]))
    with Pool(len(jobs)) as p:
        for name, n in p.imap_unordered(process, jobs):
            print("processed", name, n, flush=True)
    tasks = [(n, it) for n in RIVALS for it in items]
    rows = []
    with Pool(6) as p:
        for i, r in enumerate(p.imap_unordered(metric, tasks, chunksize=8)):
            rows.append(r)
    json.dump(rows, open(os.path.join(WORK, "results_rivals.json"), "w"))
    print("done", flush=True)
