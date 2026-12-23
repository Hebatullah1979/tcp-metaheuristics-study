"""Pilot run: every algorithm on a few bugs, small budget, to check
correctness, budget accounting and runtime before the full experiment.

Usage: python -I pilot.py <code_dir> <processed_d4jm_dir> <out_csv> [budget] [runs]
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

from tcp.core import load_d4jm  # noqa: E402
from tcp.baselines import BASELINES, additional_greedy  # noqa: E402
from tcp.metaheuristics import ALGORITHMS, run  # noqa: E402

proc = Path(sys.argv[2])
out = Path(sys.argv[3])
budget = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
runs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
bugs = ["Lang_1", "Math_5", "Chart_1", "Time_1"]

rows = []
for bug in bugs:
    s = load_d4jm(proc / f"{bug}.npz")
    ag = additional_greedy(s, np.random.default_rng(0))
    for name, fn in BASELINES.items():
        for r in range(runs):
            t0 = time.perf_counter()
            o = fn(s, np.random.default_rng(r))
            rows.append([bug, name, "-", r, s.apmc(o), s.apfd(o), 0, time.perf_counter() - t0])
    for init in ["random", "seeded"]:
        for name in ALGORITHMS:
            for r in range(runs):
                t0 = time.perf_counter()
                o, f, hist, used = run(name, s, budget, seed=1000 + r,
                                       seed_order=ag if init == "seeded" else None)
                dt = time.perf_counter() - t0
                assert used == budget, f"{name} used {used} evals"
                assert sorted(o.tolist()) == list(range(s.n))
                rows.append([bug, name, init, r, f, s.apfd(o), used, dt])
            last = [x for x in rows if x[0] == bug and x[1] == name and x[2] == init]
            print(f"{bug:8s} {name:5s} {init:6s} APMC={np.mean([x[4] for x in last]):.4f} "
                  f"APFD={np.mean([x[5] for x in last]):.4f} t={np.mean([x[7] for x in last]):.1f}s",
                  flush=True)
    for name in BASELINES:
        last = [x for x in rows if x[0] == bug and x[1] == name]
        print(f"{bug:8s} {name:16s} APMC={np.mean([x[4] for x in last]):.4f} "
              f"APFD={np.mean([x[5] for x in last]):.4f}", flush=True)

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["bug", "technique", "init", "run", "apmc", "apfd", "evals", "seconds"])
    w.writerows(rows)
