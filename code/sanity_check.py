"""Sanity checks: compaction is lossless, metrics behave, timings are acceptable.

Usage: python -I sanity_check.py <code_dir> <processed_d4jm_dir>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

from tcp.core import load_d4jm  # noqa: E402
from tcp.baselines import BASELINES  # noqa: E402

proc = Path(sys.argv[2])
rng = np.random.default_rng(1)
for bug in ["Lang_1", "Math_5", "Chart_1", "Time_1", "Closure_1"]:
    p = proc / f"{bug}.npz"
    t0 = time.perf_counter()
    full = load_d4jm(p, do_compact=False)
    comp = load_d4jm(p, do_compact=True)
    t_load = time.perf_counter() - t0

    # 1) Compaction must not change fitness.
    diffs = []
    for _ in range(5):
        o = rng.permutation(full.n)
        diffs.append(abs(full.apmc(o) - comp.apmc(o)))

    # 2) Fitness evaluation cost.
    o = rng.permutation(comp.n)
    t0 = time.perf_counter()
    for _ in range(200):
        comp.apmc(o)
    t_eval = (time.perf_counter() - t0) / 200 * 1e3

    # 3) Baselines.
    res = []
    for name, fn in BASELINES.items():
        t0 = time.perf_counter()
        order = fn(comp, rng)
        dt = time.perf_counter() - t0
        assert sorted(order.tolist()) == list(range(comp.n)), f"{name} not a permutation"
        res.append(f"{name}: APMC={comp.apmc(order):.4f} APFD={comp.apfd(order):.4f} ({dt:.2f}s)")

    print(f"\n{bug}: tests={comp.n} cols full={full.n_cols} compacted={comp.n_cols} "
          f"(x{full.n_cols / comp.n_cols:.1f}) load={t_load:.1f}s")
    print(f"  max |APMC_full - APMC_compact| = {max(diffs):.2e}")
    print(f"  APMC eval time = {t_eval:.2f} ms")
    for r in res:
        print("  " + r)
