"""Runs extra Voice variants on the SAME balanced blind-benchmark mixes and scores them with the
identical metric code (tools/bench_metrics.py). Results go to <work>/results_variants.json.

Usage: python -I tools/benchmark_variants.py <project> <work_dir> <dnsmos.onnx> <voiceprint.onnx> <pylib>
"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool

PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB = [os.path.abspath(a) for a in sys.argv[1:6]]
sys.path.insert(0, os.path.join(PROJ, "tools"))
import bench_metrics as bm  # noqa: E402

BENCH = os.path.join(PROJ, "target", "release", "voice-bench.exe")
VARIANTS = {  # name: (bench args, delay, env)
    "Voice + pause cleaner -10 dB": (["dfn3ll", "0"], 480, {"PAUSE_FLOOR": "-10"}),
    "Voice + pause cleaner -20 dB": (["dfn3ll", "0"], 480, {"PAUSE_FLOOR": "-20"}),
}


def run(job):
    name, items, part = job
    args, _, extra = VARIANTS[name]
    od = os.path.join(WORK, "out", bm.slug(name))
    os.makedirs(od, exist_ok=True)
    man = os.path.join(WORK, f"manifest_{bm.slug(name)}_{part}.tsv")
    with open(man, "w") as f:
        for it in items:
            f.write(f"{it['mix']}\t{os.path.join(od, it['id'] + '.wav')}\n")
    env = {k: v for k, v in os.environ.items() if k not in ("DF_THRESH", "ENHANCE", "HPF_HZ", "PAUSE_FLOOR")}
    env.update(extra)
    subprocess.run([BENCH, "batch", man] + args, check=True, capture_output=True, env=env)
    return name


def metric(task):
    bm.configure(PROJ, WORK, DNSMOS, VOICEPRINT, PYLIB, VARIANTS)
    return bm.metrics(task)


if __name__ == "__main__":
    items = json.load(open(os.path.join(WORK, "items.json")))
    jobs = [(n, items[k::2], k) for n in VARIANTS for k in range(2)]
    with Pool(len(jobs)) as p:
        for n in p.imap_unordered(run, jobs):
            print("processed part of", n, flush=True)
    rows = []
    with Pool(6) as p:
        for r in p.imap_unordered(metric, [(n, it) for n in VARIANTS for it in items], chunksize=8):
            rows.append(r)
    json.dump(rows, open(os.path.join(WORK, "results_variants.json"), "w"))
    print("done", flush=True)
