"""Does suite-order tie-breaking in the random-key decoding bias the main results?

decode() uses a stable argsort, so tests with equal keys (common after clipping
to [0, 1]) keep their original suite order. Here the tests of each subject are
relabelled by a random permutation (a different one per run), which makes
tie-breaking random without touching the algorithms. Same seeds and budget as
phase M, so results are compared with the stored phase-M runs.

Usage: python -I tiebreak_check.py <code_dir> <d4jm_dir> <results_dir> [--workers 7]
Writes <results_dir>/tiebreak_check.csv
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

ALGOS = ["GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO"]
RUNS = 5


class Relabelled:
    """Subject whose test i is the original test perm[i]."""

    def __init__(self, s, perm):
        self.s, self.perm, self.n = s, perm, s.n

    def apmc(self, order):
        return self.s.apmc(self.perm[order])

    def apfd(self, order):
        return self.s.apfd(self.perm[order])


def work(t):
    code, d4jm, bug, algo, run = t
    sys.path.insert(0, code)
    from tcp import core, metaheuristics as mh
    s = core.load_d4jm(Path(d4jm) / f"{bug}.npz")
    perm = np.random.default_rng(777_000 + run).permutation(s.n)
    r = Relabelled(s, perm)
    order, f, _, _ = mh.run(algo, r, 10_000, 10_000 * (ALGOS.index(algo) + 1) + run)
    return bug, algo, run, f, r.apfd(order)


def main():
    code, d4jm, res = sys.argv[1:4]
    bugs = [b for b in json.loads((Path(res) / "design.json").read_text())["main_bugs"]
            if not b.startswith("Closure")]
    sel = []                                   # first 4 sampled faults per small project
    for p in ("Chart", "Lang", "Math", "Time"):
        sel += [b for b in bugs if b.startswith(p + "_")][:4]
    tasks = [(code, d4jm, b, a, r) for b in sel for a in ALGOS for r in range(RUNS)]
    with Pool(7) as pool:
        rows = list(pool.imap_unordered(work, tasks))
    new = pd.DataFrame(rows, columns=["bug", "technique", "run", "apmc_rand", "apfd_rand"])
    old = []
    for f in (Path(res) / "parts").glob("*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r["phase"] == "M" and r["bug"] in sel and r["run"] < RUNS:
                old.append((r["bug"], r["technique"], r["run"], r["apmc"], r["apfd"]))
    old = pd.DataFrame(old, columns=["bug", "technique", "run", "apmc", "apfd"])
    d = new.merge(old, on=["bug", "technique", "run"])
    d.to_csv(Path(res) / "tiebreak_check.csv", index=False)
    print(len(d), "paired runs on", len(sel), "faults")
    print(d.groupby("technique")[["apmc", "apmc_rand", "apfd", "apfd_rand"]].mean().round(4))
    pf = d.groupby(["bug", "technique"])[["apmc", "apmc_rand"]].mean()
    for c in ("apmc", "apmc_rand"):
        print(c, "mean ranks:", pf[c].unstack().rank(axis=1, ascending=False).mean().sort_values()
              .round(2).to_dict())


if __name__ == "__main__":
    main()
