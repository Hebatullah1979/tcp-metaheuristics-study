"""Rerun of the search algorithms on ALL usable Defects4J faults (decided 5 Dec 2026,
after a review of the first draft; design fixed before any rerun result was seen).

Changes from the first main run (phase M):
  * all 346 usable faults instead of a 100-fault sample;
  * random tie-breaking: for every (fault, run) the tests are relabelled by a random
    permutation, so tests with equal random keys are no longer kept in suite order;
  * Random Search (best of the budget's random orderings) added as a reference;
  * 5 runs per fault and algorithm, 10,000 evaluations, population 30, as before.
The baselines (phase B, all 346 faults, 30 runs) are reused from the first run.

Usage:
  python -I run_rerun.py <code_dir> <processed_d4jm_dir> <out_dir> [--workers 7] [--tiny]
Output: <out_dir>/parts/worker-<pid>.jsonl (one JSON line per task), status.json,
orders/R/<bug>__<algo>__<run>.npy (final orderings, original test indices).
Resumable: finished tasks are skipped on restart.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

PROJECTS = ["Chart", "Lang", "Math", "Time", "Closure"]   # Closure (slowest) last within a run
ALGOS = ["RandomSearch", "GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO"]
RUNS, BUDGET = 5, 10_000
_G: dict = {}


class Relabelled:
    """The subject with its tests relabelled: new test i is original test perm[i]."""

    def __init__(self, s, perm):
        self.s, self.perm, self.n = s, perm, s.n

    def apmc(self, order):
        return self.s.apmc(self.perm[order])


def relabel_perm(bug: str, run: int, n: int) -> np.ndarray:
    return np.random.default_rng([run, zlib.crc32(bug.encode())]).permutation(n)


def usable_bugs(proc: Path) -> list[str]:
    out = {p: [] for p in PROJECTS}
    with open(proc / "summary.csv") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "ok":
                out[r["project"]].append(f'{r["project"]}_{r["bug"]}')
    return [b for p in PROJECTS for b in out[p]]


def build_tasks(proc: Path, tiny: bool):
    bugs = ["Lang_1", "Chart_1"] if tiny else usable_bugs(proc)
    runs, budget = (1, 300) if tiny else (RUNS, BUDGET)
    # run-major order: after each complete pass every fault has the same number of runs
    return [("R", b, a, budget, r) for r in range(runs) for b in bugs for a in ALGOS]


def task_key(t) -> str:
    return "|".join(map(str, t))


def _init_worker(code_dir, proc_dir, out_dir):
    sys.path.insert(0, code_dir)
    from tcp import core, metaheuristics  # noqa: F401
    _G.update(core=core, mh=metaheuristics, proc=Path(proc_dir), out=Path(out_dir), cache={})
    _G["fh"] = open(Path(out_dir) / "parts" / f"worker-{os.getpid()}.jsonl", "a")


def _subject(bug):
    c = _G["cache"]
    if bug not in c:
        if len(c) >= 2:
            c.pop(next(iter(c)))
        c[bug] = _G["core"].load_d4jm(_G["proc"] / f"{bug}.npz")
    return c[bug]


def _np_json(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


def _run_task(t):
    phase, bug, algo, budget, run = t
    s = _subject(bug)
    perm = relabel_perm(bug, run, s.n)
    t0 = time.perf_counter()
    order_rel, _, hist, evals = _G["mh"].run(algo, Relabelled(s, perm), budget,
                                             20_000 * (ALGOS.index(algo) + 1) + run)
    secs = time.perf_counter() - t0
    order = perm[order_rel]                       # back to original test indices
    rec = {"key": task_key(t), "phase": phase, "bug": bug, "technique": algo,
           "init": "random", "budget": budget, "run": run, "n_tests": s.n,
           "apmc": s.apmc(order), "apfd": s.apfd(order), "evals": evals,
           "seconds": round(secs, 4), "hist": hist}
    od = _G["out"] / "orders" / phase
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"{bug}__{algo}__{run}.npy", order.astype(np.int32))
    _G["fh"].write(json.dumps(rec, default=_np_json) + "\n")
    _G["fh"].flush()
    return secs


def done_keys(out: Path) -> set[str]:
    keys = set()
    for f in (out / "parts").glob("*.jsonl"):
        with open(f) as fh:
            for line in fh:
                try:
                    keys.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    pass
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
    tasks = build_tasks(Path(a.proc_dir), a.tiny)
    (out / "design.json").write_text(json.dumps(
        {"algos": ALGOS, "runs": RUNS, "budget": BUDGET, "n_tasks": len(tasks),
         "bugs": sorted({t[1] for t in tasks}), "tie_breaking": "random relabelling per (bug, run)",
         "seed": "20000*(algo index+1)+run", "relabel_seed": "[run, crc32(bug)]"}, indent=1))
    finished = done_keys(out)
    todo = [t for t in tasks if task_key(t) not in finished]
    print(f"tasks: total={len(tasks)} done={len(finished)} todo={len(todo)}", flush=True)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    start, n = time.time(), 0
    with Pool(a.workers, initializer=_init_worker, initargs=(a.code_dir, a.proc_dir, str(out))) as pool:
        for _ in pool.imap_unordered(_run_task, todo, chunksize=1):
            n += 1
            if n % 25 == 0 or n == len(todo):
                (out / "status.json").write_text(json.dumps({
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "total_tasks": len(tasks),
                    "done": len(finished) + n,
                    "percent": round(100 * (len(finished) + n) / len(tasks), 2),
                    "elapsed_hours_this_session": round((time.time() - start) / 3600, 2)}, indent=1))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
