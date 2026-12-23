"""Cost-aware, history-based TCP on real CI builds (RTPTorrent).

For a target job j (a CI build with at least one failing test class):
* Prioritizers only see history: jobs before the first job of j's build.
* Search fitness = mean APFDc of the candidate ordering replayed on the last
  K earlier failing builds (restricted to the test classes they share with j),
  using the durations recorded in those jobs.
* Evaluation = APFDc of the final ordering on job j itself, with j's real
  durations and failures. Each failing test class counts as one fault.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apfdc_vec(order: np.ndarray, cost: np.ndarray, failed: np.ndarray) -> float:
    """APFDc with unit severities, one fault per failing test (Elbaum et al., 2001)."""
    c = cost[order]
    cum = np.cumsum(c)
    total = cum[-1]
    if total <= 0:
        c = np.ones_like(c)
        cum = np.cumsum(c)
        total = cum[-1]
    fpos = np.flatnonzero(failed[order])
    m = len(fpos)
    if m == 0:
        return float("nan")
    return float(((total - cum[fpos]) + 0.5 * c[fpos]).sum() / (total * m))


class CISubject:
    """One target job with its history-based search problem."""

    def __init__(self, name, tests, cost_true, failed_true, cost_est, fail_rate,
                 last_fail_age, history):
        self.name = name
        self.tests = tests                    # test ids of job j (len n)
        self.n = len(tests)
        self.cost_true = cost_true            # durations in job j (evaluation only)
        self.failed_true = failed_true        # failures in job j (evaluation only)
        self.cost_est = cost_est              # mean historical duration (for greedy)
        self.fail_rate = fail_rate            # historical failure rate per test
        self.last_fail_age = last_fail_age    # jobs since last failure (inf if never)
        self.history = history                # list of (idx_into_j, cost, failed)
        self.evals = 0

    # search objective (named apmc for compatibility with the shared Evaluator)
    def apmc(self, order: np.ndarray) -> float:
        self.evals += 1
        rank = np.empty(self.n, dtype=np.int64)
        rank[order] = np.arange(self.n)
        vals = []
        for idx, cost, failed in self.history:
            sub = np.argsort(rank[idx], kind="stable")
            vals.append(apfdc_vec(sub, cost, failed))
        return float(np.mean(vals))

    fitness = apmc

    def apfdc(self, order: np.ndarray) -> float:
        return apfdc_vec(order, self.cost_true, self.failed_true)

    # APFD (cost-unaware) on the target job, for completeness
    def apfd(self, order: np.ndarray) -> float:
        pos = np.flatnonzero(self.failed_true[order]) + 1
        return float(1 - pos.sum() / (self.n * len(pos)) + 1 / (2 * self.n))


def build_subjects(df: pd.DataFrame, project: str, build_of: dict, max_targets: int, k_hist: int,
                   min_hist_fail: int, rng: np.random.Generator, window: int = 200):
    """Create CISubjects for up to max_targets failing builds of one project.

    df: columns job, test, duration, failed (one row per job x test class).
    build_of: job id -> build id. Jobs without a known build are ignored, because
    parallel jobs of one build may not have finished when the target job starts
    (RTPTorrent readme). Prioritizers only see jobs with an id smaller than the
    first job of the target's build. At most one target per build, and one
    replay job per earlier failing build.
    """
    df = df[df.job.isin(build_of)]
    jobs = np.sort(df.job.unique())
    by_job = {j: g for j, g in df.groupby("job", sort=False)}
    first_job: dict = {}
    for j in jobs:
        first_job.setdefault(build_of[j], j)
    # first failing job of each build, in order of job id
    rep_fail, seen = [], set()
    for j in jobs:
        if build_of[j] not in seen and by_job[j].failed.any():
            seen.add(build_of[j])
            rep_fail.append(j)
    eligible = []
    for j in rep_fail:
        cutoff = first_job[build_of[j]]
        g = by_job[j]
        n_prev = sum(h < cutoff for h in rep_fail)
        if n_prev >= min_hist_fail and len(g) >= 5 and g.failed.sum() < len(g):
            eligible.append(j)
    if not eligible:
        return []
    if len(eligible) > max_targets:
        pick = np.linspace(0, len(eligible) - 1, max_targets).round().astype(int)
        eligible = [eligible[i] for i in pick]

    out = []
    for j in eligible:
        cutoff = first_job[build_of[j]]
        pos = int(np.searchsorted(jobs, cutoff))
        # random test order, so that ties are never broken by dataset order
        g = by_job[j].sample(frac=1, random_state=int(rng.integers(2**31)))
        tests = g.test.to_numpy()
        tindex = {t: i for i, t in enumerate(tests)}
        hist_jobs = jobs[max(0, pos - window):pos]
        hist = df[df.job.isin(hist_jobs) & df.test.isin(tests)]
        stats = hist.groupby("test").agg(runs=("failed", "size"), fails=("failed", "sum"),
                                         dur=("duration", "mean"))
        med = float(hist.duration.median()) if len(hist) else 1.0
        cost_est = np.array([stats.dur.get(t, med) for t in tests], float)
        fail_rate = np.array([stats.fails.get(t, 0) / stats.runs.get(t, 1) for t in tests], float)
        # recency of last failure, in jobs
        last_age = np.full(len(tests), np.inf)
        fh = hist[hist.failed == 1]
        if len(fh):
            for t, lj in fh.groupby("test").job.max().items():
                last_age[tindex[t]] = pos - int(np.searchsorted(jobs, lj))
        # replay set: last k earlier failing builds, restricted to shared tests
        history = []
        for h in [h for h in rep_fail if h < cutoff][-k_hist:]:
            gh = by_job[h]
            gh = gh[gh.test.isin(tindex)]
            if len(gh) and gh.failed.any():
                idx = np.array([tindex[t] for t in gh.test], dtype=np.int64)
                history.append((idx, gh.duration.to_numpy(float), gh.failed.to_numpy(bool)))
        if not history:
            continue
        s = CISubject(f"{project}#{j}", tests, g.duration.to_numpy(float),
                      g.failed.to_numpy(bool), cost_est, fail_rate, last_age, history)
        # leakage guard: nothing the prioritizers use may come from the target's build
        assert all(build_of[h] != build_of[j] for h in hist_jobs)
        out.append(s)
    return out


# ------------------------------------------------------------- baselines (history only)
def ci_random(s: CISubject, rng):
    return rng.permutation(s.n)


def ci_failrate(s: CISubject, rng):
    """Highest historical failure rate first; ties by shorter estimated duration."""
    return np.lexsort((rng.random(s.n), s.cost_est, -s.fail_rate))


def ci_recent(s: CISubject, rng):
    """Most recently failed first; ties by shorter estimated duration."""
    return np.lexsort((rng.random(s.n), s.cost_est, s.last_fail_age))


def ci_ratio(s: CISubject, rng):
    """Cost-aware greedy: failure rate per second of estimated cost."""
    score = (s.fail_rate + 1e-6) / np.maximum(s.cost_est, 1e-3)
    return np.lexsort((rng.random(s.n), -score))


def ci_optimal(s: CISubject, rng):
    """Oracle upper bound (uses the target job's failures and durations)."""
    return np.lexsort((s.cost_true, ~s.failed_true))


CI_BASELINES = {"Random": ci_random, "FailRate": ci_failrate, "RecentFail": ci_recent,
                "CostRatio": ci_ratio, "Optimal": ci_optimal}
