"""Checks made while reviewing the first full draft (exploratory, not in the paper).

1. Assay sensitivity: is Additional Greedy > Random visible on the 100-fault sample?
2. Random search (best of 10,000 random orderings) vs the metaheuristics on APMC.

Usage: python -I review_checks.py <code_dir> <d4jm_dir> <results_dir>
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

RUNS, BUDGET = 5, 10_000


def random_search(t):
    code, d4jm, bug, run = t
    sys.path.insert(0, code)
    from tcp import core
    s = core.load_d4jm(Path(d4jm) / f"{bug}.npz")
    rng = np.random.default_rng(555_000 + run)
    best, order = -1.0, None
    for _ in range(BUDGET):
        o = rng.permutation(s.n)
        f = s.apmc(o)
        if f > best:
            best, order = f, o
    return bug, run, best, s.apfd(order)


def boot(d, rng):
    m = rng.choice(d, (10_000, len(d))).mean(axis=1)
    return f"{d.mean():+.3f} [{np.quantile(m, .025):+.3f}, {np.quantile(m, .975):+.3f}]"


def main():
    code, d4jm, res = sys.argv[1:4]
    main_bugs = json.loads((Path(res) / "design.json").read_text())["main_bugs"]
    rows = []
    for f in (Path(res) / "parts").glob("*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r["phase"] in "BM":
                rows.append((r["bug"], r["technique"], r["run"], r["apmc"], r["apfd"], r["key"]))
    df = pd.DataFrame(rows, columns=["bug", "technique", "run", "apmc", "apfd", "key"]).drop_duplicates("key")
    per = df.groupby(["bug", "technique"]).apfd.mean().unstack()
    d = per.AdditionalGreedy - per.Random
    rng = np.random.default_rng(1)
    for name, x in (("all 346", d), ("sample 100", d[d.index.isin(main_bugs)]),
                    ("other 246", d[~d.index.isin(main_bugs)])):
        print(f"AG - Random APFD, {name}: n={len(x)} {boot(x.values, rng)} wilcoxon p={wilcoxon(x).pvalue:.4f}")
    g = d.groupby(d.index.str.split("_").str[0])
    print("per project (all faults):", g.agg(["size", "mean"]).round(3).to_dict("index"))

    sel = [b for p in ("Chart", "Lang", "Math", "Time")
           for b in [x for x in main_bugs if x.startswith(p + "_")][:4]]
    with Pool(7) as pool:
        rs = pd.DataFrame(pool.map(random_search, [(code, d4jm, b, r) for b in sel for r in range(RUNS)], 1),
                          columns=["bug", "run", "apmc", "apfd"])
    m = df[df.bug.isin(sel) & (df.run < RUNS)].groupby(["bug", "technique"]).apmc.mean().unstack()
    m["RandomSearch"] = rs.groupby("bug").apmc.mean()
    print(f"\nMean APMC on {len(sel)} faults, {RUNS} runs:\n{m.mean().sort_values(ascending=False).round(4)}")
    print("faults where technique > RandomSearch:",
          {c: int((m[c] > m.RandomSearch).sum()) for c in m.columns if c != "RandomSearch"})


if __name__ == "__main__":
    main()
