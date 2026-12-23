"""Controlled tie-breaking experiment (decided 19 Dec 2026 after an external review; design
fixed before any of its results were seen).

The comparison in the paper (rerun vs first run on the 100-fault sample) changed the number
of runs and the seeds together with the tie-breaking. Here only the tie-breaking changes:
  * faults: the 100 faults of the first stratified sample (design.json "main_bugs");
  * algorithms: all 8 of the rerun; 5 runs; 10,000 evaluations; population 30;
  * algorithm seed identical to the rerun: 20000*(algo index+1)+run;
  * tests are NOT relabelled (identity permutation), so equal random keys stay in suite order.
Each task pairs with the rerun task (same bug, algorithm, run, seed) that used random
relabelling. GA and Random Search decode permutations directly, so for them ties cannot
matter and any difference is seed noise (negative controls).

Usage:
  python -I run_tiebreak.py <code_dir> <processed_d4jm_dir> <full_dir> <out_dir> [--workers 7]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import run_rerun as R  # noqa: E402  (same algorithms, seeds, worker set-up)

PHASE = "T"


def _run_task(t):
    phase, bug, algo, budget, run = t
    s = R._subject(bug)
    perm = np.arange(s.n)                         # identity: suite-order tie-breaking
    t0 = time.perf_counter()
    order, _, hist, evals = R._G["mh"].run(algo, R.Relabelled(s, perm), budget,
                                           20_000 * (R.ALGOS.index(algo) + 1) + run)
    secs = time.perf_counter() - t0
    rec = {"key": R.task_key(t), "phase": phase, "bug": bug, "technique": algo,
           "init": "random", "budget": budget, "run": run, "n_tests": s.n,
           "apmc": s.apmc(order), "apfd": s.apfd(order), "evals": evals,
           "seconds": round(secs, 4), "hist": hist, "ties": "suite"}
    R._G["fh"].write(json.dumps(rec, default=R._np_json) + "\n")
    R._G["fh"].flush()
    return secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code_dir")
    ap.add_argument("proc_dir")
    ap.add_argument("full_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    bugs = json.loads((Path(a.full_dir) / "design.json").read_text())["main_bugs"]
    order = {p: i for i, p in enumerate(R.PROJECTS)}            # Closure last within a run
    bugs = sorted(bugs, key=lambda b: (order[b.split("_")[0]], b))
    tasks = [(PHASE, b, al, R.BUDGET, r) for r in range(R.RUNS) for b in bugs for al in R.ALGOS]
    (out / "design.json").write_text(json.dumps(
        {"algos": R.ALGOS, "runs": R.RUNS, "budget": R.BUDGET, "n_tasks": len(tasks), "bugs": bugs,
         "tie_breaking": "suite order (identity labelling)",
         "seed": "20000*(algo index+1)+run (same as rerun)"}, indent=1))
    finished = R.done_keys(out)
    todo = [t for t in tasks if R.task_key(t) not in finished]
    print(f"tasks: total={len(tasks)} done={len(finished)} todo={len(todo)}", flush=True)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    start, n = time.time(), 0
    with Pool(a.workers, initializer=R._init_worker, initargs=(a.code_dir, a.proc_dir, str(out))) as pool:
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
