"""Budget experiment (decided 19 Dec 2026 after an external review; design fixed before any of
its results were seen). Replaces the earlier 10-fault budget experiment (phase C), which
used suite-order tie-breaking.

Part 1, 50,000 evaluations ("B50"):
  * faults: all 223 usable faults of Chart, Lang, Math and Time, plus the 20 Closure faults
    of the first stratified sample (design.json "main_bugs"); 243 faults;
  * all 8 algorithms of the rerun, 5 runs, population 30.
Part 2, 100,000 evaluations ("B100"):
  * GWO and DE (the two best optimisers at 10,000 evaluations), the same 20 Closure faults,
    5 runs.
Everything else is identical to the 10,000-evaluation rerun: random tie-breaking by the same
relabelling permutation per (fault, run) and the same algorithm seed 20000*(algo index+1)+run.
Each task therefore pairs with the rerun task of the same fault, algorithm and run; only the
budget differs (time-varying parameters follow the fraction of the budget spent).

Planned analysis: per fault, mean over runs; paired differences (larger budget minus 10,000)
in APMC and APFD with bootstrap CIs and Wilcoxon tests (Holm over all comparisons), reported
separately for Closure and the other projects; the +-0.05 APFD equivalence margin applies.

Usage:
  python -I run_budget.py <code_dir> <processed_d4jm_dir> <full_dir> <out_dir> [--workers 7] [--tiny]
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

sys.path.insert(0, str(Path(__file__).parent))
import run_rerun as R  # noqa: E402  (same algorithms, seeds, relabelling, worker set-up)

B100_ALGOS = ["GWO", "DE"]


def build_tasks(proc: Path, full: Path, tiny: bool):
    bugs = R.usable_bugs(proc)
    closure = [b for b in json.loads((full / "design.json").read_text())["main_bugs"]
               if b.startswith("Closure_")]
    other = [b for b in bugs if not b.startswith("Closure_")]
    rank = {p: i for i, p in enumerate(R.PROJECTS)}
    b50 = sorted(other, key=lambda b: (rank[b.split("_")[0]], b)) + sorted(closure)
    b100 = sorted(closure)
    if tiny:
        b50, b100 = ["Lang_1", "Chart_1"], ["Lang_1"]
        budgets = (300, 600)
        runs = 1
    else:
        budgets = (50_000, 100_000)
        runs = R.RUNS
    # run-major within each part, so an interrupted part still has balanced runs per fault
    t = [("B50", b, a, budgets[0], r) for r in range(runs) for b in b50 for a in R.ALGOS]
    t += [("B100", b, a, budgets[1], r) for r in range(runs) for b in b100 for a in B100_ALGOS]
    return t, b50, b100


def _run_task(t):
    phase, bug, algo, budget, run = t
    s = R._subject(bug)
    perm = R.relabel_perm(bug, run, s.n)            # same relabelling as the rerun
    t0 = time.perf_counter()
    order_rel, _, hist, evals = R._G["mh"].run(algo, R.Relabelled(s, perm), budget,
                                               20_000 * (R.ALGOS.index(algo) + 1) + run)
    secs = time.perf_counter() - t0
    order = perm[order_rel]
    rec = {"key": R.task_key(t), "phase": phase, "bug": bug, "technique": algo,
           "init": "random", "budget": budget, "run": run, "n_tests": s.n,
           "apmc": s.apmc(order), "apfd": s.apfd(order), "evals": evals,
           "seconds": round(secs, 4), "hist": hist}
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
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    tasks, b50, b100 = build_tasks(Path(a.proc_dir), Path(a.full_dir), a.tiny)
    (out / "design.json").write_text(json.dumps(
        {"algos_b50": R.ALGOS, "algos_b100": B100_ALGOS, "runs": R.RUNS,
         "budgets": sorted({t[3] for t in tasks}), "n_tasks": len(tasks),
         "bugs_b50": b50, "bugs_b100": b100,
         "tie_breaking": "random relabelling per (bug, run), same as rerun",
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
