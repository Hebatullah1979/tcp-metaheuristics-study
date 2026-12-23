"""Full experiment runner: resumable, parallel, keeps the PC awake.

Usage:
  python -I run_experiment.py <code_dir> <processed_d4jm_dir> <out_dir> [--workers 7] [--tiny]

Phases (executed in this order so partial results are already useful):
  B  Baselines (Random, TotalGreedy, AdditionalGreedy) on ALL usable bugs, 30 runs.
  M  Main study: 7 metaheuristics, random init, 10,000 evals, 30 runs, 100 bugs
     (20 per project, stratified random sample, seed 2026).
  S  Seeded variant: 7 metaheuristics initialised with Additional Greedy,
     10,000 evals, 10 runs, 25 bugs (first 5 sampled bugs per project).
  C  Budget scaling: 7 metaheuristics, random init, 1,000 and 50,000 evals,
     10 runs, 10 bugs (first 2 sampled bugs per project).

Each finished task appends one JSON line to <out_dir>/parts/worker-<pid>.jsonl.
On restart, finished tasks are skipped. Progress: <out_dir>/status.json.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# One BLAS thread per worker; parallelism comes from processes.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

PROJECTS = ["Chart", "Closure", "Lang", "Math", "Time"]
ALGOS = ["GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO"]
BASELINES = ["Random", "TotalGreedy", "AdditionalGreedy"]
SAMPLE_SEED = 2026
ORDERS_KEPT = 5          # store final orderings of runs 0..4 (for Kendall tau analysis)

_G: dict = {}            # per-worker globals


def keep_awake(on: bool):
    """Prevent Windows sleep while the experiment runs (reverts automatically)."""
    if os.name != "nt":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def usable_bugs(proc: Path) -> dict[str, list[str]]:
    out = {p: [] for p in PROJECTS}
    with open(proc / "summary.csv") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "ok":
                out[r["project"]].append(f'{r["project"]}_{r["bug"]}')
    return out


def build_tasks(proc: Path, tiny: bool):
    bugs = usable_bugs(proc)
    rng = np.random.default_rng(SAMPLE_SEED)
    sample = {p: [str(b) for b in rng.permutation(bugs[p])[:20]] for p in PROJECTS}
    all_bugs = [b for p in PROJECTS for b in bugs[p]]
    main = [b for p in PROJECTS for b in sample[p]]
    seeded = [b for p in PROJECTS for b in sample[p][:5]]
    scaling = [b for p in PROJECTS for b in sample[p][:2]]

    if tiny:   # quick functional test of the runner
        all_bugs, main, seeded, scaling = ["Lang_1"], ["Lang_1"], ["Lang_1"], ["Lang_1"]
        R_b, R_m, R_s, R_c, B_m, B_c = 2, 2, 1, 1, 300, [100, 600]
    else:
        R_b, R_m, R_s, R_c, B_m, B_c = 30, 30, 10, 10, 10_000, [1_000, 50_000]

    tasks = []
    for b in all_bugs:
        for t in BASELINES:
            for r in range(R_b):
                tasks.append(("B", b, t, "-", 0, r))
    for b in main:
        for a in ALGOS:
            for r in range(R_m):
                tasks.append(("M", b, a, "random", B_m, r))
    for b in seeded:
        for a in ALGOS:
            for r in range(R_s):
                tasks.append(("S", b, a, "seeded", B_m, r))
    for budget in B_c:
        for b in scaling:
            for a in ALGOS:
                for r in range(R_c):
                    tasks.append(("C", b, a, "random", budget, r))
    design = {"sample_seed": SAMPLE_SEED, "main_bugs": main, "seeded_bugs": seeded,
              "scaling_bugs": scaling, "n_all_bugs": len(all_bugs),
              "runs": {"B": R_b, "M": R_m, "S": R_s, "C": R_c},
              "budgets": {"M": B_m, "S": B_m, "C": B_c}}
    return tasks, design


def task_key(t) -> str:
    return "|".join(map(str, t))


def _init_worker(code_dir, proc_dir, out_dir):
    sys.path.insert(0, code_dir)
    from tcp import baselines, core, metaheuristics  # noqa: F401
    _G.update(core=core, base=baselines, mh=metaheuristics, proc=Path(proc_dir),
              out=Path(out_dir), cache={}, ag={})
    _G["fh"] = open(Path(out_dir) / "parts" / f"worker-{os.getpid()}.jsonl", "a")


def _subject(bug):
    c = _G["cache"]
    if bug not in c:
        if len(c) >= 2:
            c.pop(next(iter(c)))
        c[bug] = _G["core"].load_d4jm(_G["proc"] / f"{bug}.npz")
    return c[bug]


def _greedy_seed(bug, s):
    if bug not in _G["ag"]:
        _G["ag"][bug] = _G["base"].additional_greedy(s, np.random.default_rng(0))
    return _G["ag"][bug]


def _np_json(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _run_task(t):
    phase, bug, tech, init, budget, run = t
    s = _subject(bug)
    t0 = time.perf_counter()
    hist = []
    if phase == "B":
        order = _G["base"].BASELINES[tech](s, np.random.default_rng(run))
        evals = 0
    else:
        seed_order = _greedy_seed(bug, s) if init == "seeded" else None
        seed = 10_000 * (ALGOS.index(tech) + 1) + run      # independent of phase
        order, _, hist, evals = _G["mh"].run(tech, s, budget, seed, seed_order=seed_order)
    secs = time.perf_counter() - t0
    rec = {"key": task_key(t), "phase": phase, "bug": bug, "technique": tech,
           "init": init, "budget": budget, "run": run, "n_tests": s.n,
           "apmc": s.apmc(order), "apfd": s.apfd(order), "evals": evals,
           "seconds": round(secs, 4), "hist": hist}
    if run < ORDERS_KEPT and phase in ("B", "M"):
        od = _G["out"] / "orders" / phase
        od.mkdir(parents=True, exist_ok=True)
        np.save(od / f"{bug}__{tech}__{run}.npy", order.astype(np.int32))
    _G["fh"].write(json.dumps(rec, default=_np_json) + "\n")
    _G["fh"].flush()
    return phase, secs


def done_keys(out: Path) -> set[str]:
    keys = set()
    for f in (out / "parts").glob("*.jsonl"):
        with open(f) as fh:
            for line in fh:
                try:
                    keys.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    pass          # partially written last line after a crash
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code_dir")
    ap.add_argument("proc_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()

    out = Path(a.out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    tasks, design = build_tasks(Path(a.proc_dir), a.tiny)
    (out / "design.json").write_text(json.dumps(design, indent=1))
    finished = done_keys(out)
    todo = [t for t in tasks if task_key(t) not in finished]
    total = len(tasks)
    print(f"tasks: total={total} done={len(finished)} todo={len(todo)}", flush=True)

    keep_awake(True)
    start = time.time()
    n_done_now = 0
    by_phase = {}
    try:
        with Pool(a.workers, initializer=_init_worker,
                  initargs=(a.code_dir, a.proc_dir, str(out))) as pool:
            # chunksize 1 keeps load balanced; tasks are grouped by bug for cache reuse.
            for phase, secs in pool.imap_unordered(_run_task, todo, chunksize=1):
                n_done_now += 1
                by_phase[phase] = by_phase.get(phase, 0) + 1
                if n_done_now % 25 == 0 or n_done_now == len(todo):
                    el = time.time() - start
                    rate = n_done_now / el
                    status = {
                        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_tasks": total,
                        "done": len(finished) + n_done_now,
                        "percent": round(100 * (len(finished) + n_done_now) / total, 2),
                        "done_this_session_by_phase": by_phase,
                        "elapsed_hours_this_session": round(el / 3600, 2),
                        "note": "ETA is rough: later phases have heavier tasks",
                        "eta_hours_rough": round((len(todo) - n_done_now) / rate / 3600, 1),
                    }
                    (out / "status.json").write_text(json.dumps(status, indent=1))
    finally:
        keep_awake(False)
    (out / "status.json").write_text(json.dumps(
        {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "total_tasks": total,
         "done": len(done_keys(out)), "finished": True}, indent=1))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
