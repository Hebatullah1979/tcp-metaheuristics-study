"""Kendall tau between saved orderings of one fault (worker function for a process pool;
kept in its own module so that worker processes do not import the analysis script)."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats


def kendall_bug(args):
    """args = (bug, {technique: orders_dir}, runs). Returns (between, within) mean taus:
    between techniques for the same run index, and between consecutive runs of one technique."""
    bug, dirs, runs = args
    taus, within, prev = {}, {}, {}
    for run in range(runs):
        ranks = {}
        for t, d in dirs.items():
            f = Path(d) / f"{bug}__{t}__{run}.npy"
            if f.exists():
                o = np.load(f)
                r = np.empty(len(o), dtype=np.int64)
                r[o] = np.arange(len(o))
                ranks[t] = r
        for t, r in ranks.items():
            if t in prev:
                within.setdefault(t, []).append(stats.kendalltau(prev[t], r).statistic)
        for a, b in combinations(ranks, 2):
            taus.setdefault((a, b), []).append(stats.kendalltau(ranks[a], ranks[b]).statistic)
        prev = ranks
    return {k: float(np.mean(v)) for k, v in taus.items()}, {k: float(np.mean(v)) for k, v in within.items()}
