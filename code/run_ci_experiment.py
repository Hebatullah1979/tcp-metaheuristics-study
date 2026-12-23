"""Cost-aware CI experiment on RTPTorrent (resumable, parallel).

Usage:
  python -I run_ci_experiment.py <code_dir> <processed_rtp_dir> <out_dir> [--workers 7] [--tiny]

Step 1 (main process): build target-job subjects per project -> <out_dir>/subjects/<project>.pkl
Step 2 (pool): for every subject run
  * baselines Random, FailRate, RecentFail, CostRatio (10 runs) and Optimal (1 run)
  * 7 metaheuristics (random init, 10 runs, 10,000 evaluations)
Each finished task -> one JSON line in <out_dir>/parts/. Finished tasks are skipped on restart.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# RandomSearch was appended on 7 Dec 2026 (after the review); keeping it last leaves the
# seeds of the other algorithms unchanged, so the resumable runner only adds its runs.
ALGOS = ["GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO", "RandomSearch"]
SEED = 2026
_G: dict = {}


def build(code_dir, rtp_dir: Path, out: Path, tiny: bool):
    sys.path.insert(0, code_dir)
    from tcp.ci import build_subjects
    sd = out / "subjects"
    sd.mkdir(parents=True, exist_ok=True)
    files = sorted(rtp_dir.glob("*.csv.gz"))
    if tiny:
        files = files[:1]
    summary = []
    jb = np.load(rtp_dir / "job_builds.npz")          # from map_rtp_builds.py
    build_of = dict(zip(jb["job"].tolist(), jb["build"].tolist()))
    for f in files:
        proj = f.name[:-len(".csv.gz")]
        pk = sd / f"{proj}.pkl"
        if not pk.exists():
            df = pd.read_csv(f)
            subs = build_subjects(df, proj, build_of, max_targets=3 if tiny else 20, k_hist=10,
                                  min_hist_fail=5, rng=np.random.default_rng(SEED))
            with open(pk, "wb") as fh:
                pickle.dump(subs, fh)
        with open(pk, "rb") as fh:
            subs = pickle.load(fh)
        summary.append((proj, len(subs)))
        print(f"{proj}: {len(subs)} target jobs", flush=True)
    return summary


def tasks_for(summary, tiny):
    runs, budget = (2, 300) if tiny else (10, 10_000)
    t = []
    for proj, n in summary:
        for k in range(n):
            for b in ["Random", "FailRate", "RecentFail", "CostRatio"]:
                for r in range(runs):
                    t.append(("CI", proj, k, b, 0, r))
            t.append(("CI", proj, k, "Optimal", 0, 0))
            for a in ALGOS:
                for r in range(runs):
                    t.append(("CI", proj, k, a, budget, r))
    return t


def key(t):
    return "|".join(map(str, t))


def _init(code_dir, out_dir):
    sys.path.insert(0, code_dir)
    from tcp import ci, metaheuristics
    _G.update(ci=ci, mh=metaheuristics, out=Path(out_dir), cache={})
    _G["fh"] = open(Path(out_dir) / "parts" / f"worker-{os.getpid()}.jsonl", "a")


def _subjects(proj):
    c = _G["cache"]
    if proj not in c:
        if len(c) >= 3:
            c.pop(next(iter(c)))
        with open(_G["out"] / "subjects" / f"{proj}.pkl", "rb") as fh:
            c[proj] = pickle.load(fh)
    return c[proj]


def _run(t):
    _, proj, k, tech, budget, run = t
    s = _subjects(proj)[k]
    t0 = time.perf_counter()
    if tech in _G["ci"].CI_BASELINES:
        order = _G["ci"].CI_BASELINES[tech](s, np.random.default_rng(run))
        fit, evals = s.apmc(order), 0
    else:
        seed = 10_000 * (ALGOS.index(tech) + 1) + run
        order, fit, _, evals = _G["mh"].run(tech, s, budget, seed)
    rec = {"key": key(t), "project": proj, "target": k, "job": s.name, "technique": tech,
           "budget": budget, "run": run, "n_tests": s.n,
           "n_failing": int(s.failed_true.sum()), "hist_fitness": float(fit),
           "apfdc": s.apfdc(order), "apfd": s.apfd(order), "evals": int(evals),
           "seconds": round(time.perf_counter() - t0, 4)}
    _G["fh"].write(json.dumps(rec) + "\n")
    _G["fh"].flush()
    return 1


def done_keys(out: Path):
    ks = set()
    for f in (out / "parts").glob("*.jsonl"):
        for line in open(f):
            try:
                ks.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code_dir")
    ap.add_argument("rtp_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    summary = build(a.code_dir, Path(a.rtp_dir), out, a.tiny)
    tasks = tasks_for(summary, a.tiny)
    done = done_keys(out)
    todo = [t for t in tasks if key(t) not in done]
    print(f"tasks: total={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)
    start, n = time.time(), 0
    with Pool(a.workers, initializer=_init, initargs=(a.code_dir, str(out))) as pool:
        for _ in pool.imap_unordered(_run, todo, chunksize=4):
            n += 1
            if n % 100 == 0 or n == len(todo):
                el = time.time() - start
                (out / "status.json").write_text(json.dumps({
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "total": len(tasks),
                    "done": len(done) + n, "percent": round(100 * (len(done) + n) / len(tasks), 2),
                    "eta_hours": round((len(todo) - n) / (n / el) / 3600, 2)}, indent=1))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
