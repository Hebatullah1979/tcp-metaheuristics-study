"""Core data structures, metrics and fitness for coverage-based TCP.

Conventions
-----------
* An ordering is a permutation (np.ndarray of test indices), first = run first.
* Positions are 1-based in the formulas (as in the TCP literature).
* Search algorithms only ever see coverage (APMC fitness). Fault information
  (failing tests) is used *only* for final evaluation (APFD), never for search.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp


def compact(cov: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """Lossless element compaction (Epitropakis et al., 2015).

    Elements (columns) covered by exactly the same set of tests are merged
    into one column whose weight is the number of merged elements; uncovered
    elements are dropped. The weighted APMC equals the uncompacted APMC
    exactly, so only the evaluation cost changes.
    """
    csc = cov.tocsc()
    csc.sort_indices()
    keys = {}
    keep_cols, weights = [], []
    for j in range(csc.shape[1]):
        a, b = csc.indptr[j], csc.indptr[j + 1]
        if a == b:
            continue
        k = csc.indices[a:b].tobytes()
        if k in keys:
            weights[keys[k]] += 1
        else:
            keys[k] = len(keep_cols)
            keep_cols.append(j)
            weights.append(1)
    return csc[:, keep_cols].tocsr(), np.asarray(weights, dtype=np.float64)


def load_d4jm(npz_path: Path, do_compact: bool = True) -> "WeightedSubject":
    d = np.load(npz_path, allow_pickle=False)
    shape = tuple(d["shape"])
    data = np.ones(len(d["cov_indices"]), dtype=bool)
    cov = sp.csr_matrix((data, d["cov_indices"], d["cov_indptr"]), shape=shape)
    if do_compact:
        cov_c, w = compact(cov)
    else:
        csc = cov.tocsc()
        nonempty = np.flatnonzero(np.diff(csc.indptr) > 0)
        cov_c, w = csc[:, nonempty].tocsr(), np.ones(len(nonempty))
    return WeightedSubject(npz_path.stem, cov_c, d["failing"].astype(np.int64), shape[0], w)


class WeightedSubject:
    """Subject with element weights (from compaction) and fast APMC."""

    def __init__(self, name, cov, failing, n_tests, weights, cost=None):
        self.name = name
        self.cov = cov.tocsr()
        self.failing = failing
        self.n = n_tests
        self.w = weights
        self.W = weights.sum()            # = number of original covered elements
        csc = self.cov.tocsc()
        csc.sort_indices()
        self._rows = csc.indices
        self._starts = csc.indptr[:-1]
        self.n_cols = csc.shape[1]
        self.cost = cost
        self.evals = 0

    # ---------------- fitness (search objective) ----------------
    def apmc(self, order: np.ndarray) -> float:
        """Average Percentage of Method Coverage (higher is better).

        APMC = 1 - sum_j w_j * TF_j / (n * W) + 1 / (2n)
        where TF_j is the 1-based position of the first test covering element j.
        """
        self.evals += 1
        rank = np.empty(self.n, dtype=np.int64)
        rank[order] = np.arange(1, self.n + 1)
        tf = np.minimum.reduceat(rank[self._rows], self._starts)
        return 1.0 - float(tf @ self.w) / (self.n * self.W) + 1.0 / (2 * self.n)

    # ---------------- evaluation (never used by search) ----------------
    def apfd(self, order: np.ndarray) -> float:
        """APFD for the single real fault of a Defects4J bug.

        The fault counts as detected by the first fault-revealing test:
        APFD = 1 - TF / n + 1 / (2n).
        """
        rank = np.empty(self.n, dtype=np.int64)
        rank[order] = np.arange(1, self.n + 1)
        tf = rank[self.failing].min()
        return 1.0 - tf / self.n + 1.0 / (2 * self.n)


def apfdc(order: np.ndarray, cost: np.ndarray, fault_tests: list[np.ndarray],
          severity: np.ndarray | None = None) -> float:
    """Cost-cognizant APFD (Elbaum et al., 2001).

    order       : permutation of test indices
    cost        : execution cost per test (same indexing as tests)
    fault_tests : for each fault, the indices of tests that reveal it
    severity    : per-fault severity (defaults to 1)
    """
    m = len(fault_tests)
    if m == 0:
        return float("nan")
    sev = np.ones(m) if severity is None else np.asarray(severity, float)
    c = cost[order]
    cum = np.cumsum(c)
    total = cum[-1]
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order))
    num = 0.0
    for f, ts in enumerate(fault_tests):
        k = pos[ts].min()                # 0-based position of first detecting test
        num += sev[f] * (total - cum[k] + 0.5 * c[k])
    return num / (total * sev.sum())
