"""Non-search baselines for coverage-based TCP.

All baselines use coverage only (no fault information). Ties are broken
randomly using the supplied generator, as is standard practice.
"""
from __future__ import annotations

import numpy as np

from .core import WeightedSubject


def random_order(s: WeightedSubject, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(s.n)


def total_greedy(s: WeightedSubject, rng: np.random.Generator) -> np.ndarray:
    """Order by total (weighted) number of covered elements, descending."""
    score = s.cov @ s.w
    tiebreak = rng.random(s.n)
    return np.lexsort((tiebreak, -score))


def additional_greedy(s: WeightedSubject, rng: np.random.Generator) -> np.ndarray:
    """Additional greedy with reset (Rothermel et al., 1999; Li et al., 2007).

    Repeatedly pick the test that covers the most not-yet-covered (weighted)
    elements; when no remaining test adds coverage, reset the covered set.
    Gains are updated incrementally through the column structure, so the
    total cost is O(nnz + n^2) with a vectorised argmax.
    """
    csr = s.cov
    csc = csr.tocsc()
    w = s.w
    n = s.n
    remaining = np.ones(n, dtype=bool)
    covered = np.zeros(csr.shape[1], dtype=bool)
    full_gain = (csr @ w).astype(np.float64)
    has_cov = full_gain > 0
    noise = rng.random(n) * 1e-9          # random tie-breaking
    # 'g' holds gain + noise for remaining tests and -inf for used ones.
    g = full_gain + noise
    n_cov_left = int(has_cov.sum())
    order = []
    while len(order) < n:
        best = int(np.argmax(g))
        if g[best] < 1e-6:
            # No remaining test adds coverage.
            if n_cov_left == 0:
                # Only zero-coverage tests remain: append them randomly.
                order.extend(rng.permutation(np.flatnonzero(remaining)).tolist())
                break
            # Reset the covered set and recompute gains of remaining tests.
            covered[:] = False
            g = np.where(remaining, full_gain + noise, -np.inf)
            continue
        order.append(best)
        remaining[best] = False
        g[best] = -np.inf
        if has_cov[best]:
            n_cov_left -= 1
        a, b = csr.indptr[best], csr.indptr[best + 1]
        newly = csr.indices[a:b][~covered[csr.indices[a:b]]]
        covered[newly] = True
        for j in newly:
            ca, cb = csc.indptr[j], csc.indptr[j + 1]
            g[csc.indices[ca:cb]] -= w[j]      # -inf entries stay -inf
    return np.asarray(order, dtype=np.int64)


BASELINES = {
    "Random": random_order,
    "TotalGreedy": total_greedy,
    "AdditionalGreedy": additional_greedy,
}
