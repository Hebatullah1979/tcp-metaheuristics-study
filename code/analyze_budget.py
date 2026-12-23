"""Analysis of the budget experiment (run_budget.py), as planned in its docstring.

Each B50/B100 task is paired with the 10,000-evaluation rerun task of the same fault, algorithm
and run (same seed and relabelling). Unit: the fault (mean over its 5 runs). Comparisons
(larger budget minus 10,000), reported separately for Closure (20 faults) and the other projects
(223 faults): 8 algorithms x 2 groups at 50,000, plus GWO and DE on Closure at 100,000 = 18
comparisons per metric, each with a 95% bootstrap CI and a Wilcoxon signed-rank test, Holm over
the 18. The +-0.05 APFD equivalence margin applies (equivalent if the CI lies inside it).
Descriptive: mean levels per budget, additional greedy and Random on the same faults, run time.

Usage: python -I analyze_budget.py <budget_dir> <rerun_dir> <full_dir> <paper_dir> <out_md>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ALGOS = ["RandomSearch", "GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO"]
LABEL = {"RandomSearch": "Random search"}
B = 10_000
MARGIN = 0.05
RNG = np.random.default_rng(20261223)


def load(d: Path, phases: set[str]) -> dict:
    out = {}
    for f in (d / "parts").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["phase"] in phases:
                    out[(r["phase"], r["bug"], r["technique"], r["run"])] = r
    return out


def boot_ci(x):
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    order = np.argsort(p)
    adj, run = [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def f3(v):
    return f"${v:+.3f}$"


def main():
    bdir, rdir, fdir, pdir, out_md = map(Path, sys.argv[1:6])
    Bx = load(bdir, {"B50", "B100"})
    R = load(rdir, {"R"})
    NS = load(fdir, {"B"})                     # non-search prioritizers, 30 runs each

    def fault_mean(D, phase, bug, algo, metric, runs=range(5)):
        return float(np.mean([D[(phase, bug, algo, r)][metric] for r in runs]))

    b50_bugs = sorted({k[1] for k in Bx if k[0] == "B50"})
    clos = [b for b in b50_bugs if b.startswith("Closure")]
    other = [b for b in b50_bugs if not b.startswith("Closure")]

    def complete(phase, bugs, algos):
        return [b for b in bugs if all((phase, b, a, r) in Bx for a in algos for r in range(5))]

    groups = {"other": complete("B50", other, ALGOS), "closure": complete("B50", clos, ALGOS)}
    b100_bugs = complete("B100", clos, ["GWO", "DE"])

    comps = []                                  # (group, budget, algo, bugs, phase)
    for g in ("other", "closure"):
        for a in ALGOS:
            comps.append((g, 50_000, a, groups[g], "B50"))
    for a in ("GWO", "DE"):
        comps.append(("closure", 100_000, a, b100_bugs, "B100"))

    res = []
    for g, bud, a, bugs, ph in comps:
        row = dict(group=g, budget=bud, algo=a, n=len(bugs))
        for m in ("apmc", "apfd"):
            d = np.array([fault_mean(Bx, ph, b, a, m) - fault_mean(R, "R", b, a, m) for b in bugs])
            row[m] = d.mean()
            row[m + "_ci"] = boot_ci(d)
            row[m + "_p"] = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            row[m + "_10k"] = np.mean([fault_mean(R, "R", b, a, m) for b in bugs])
            row[m + "_big"] = np.mean([fault_mean(Bx, ph, b, a, m) for b in bugs])
        row["sec_big"] = np.mean([Bx[(ph, b, a, r)]["seconds"] for b in bugs for r in range(5)])
        row["sec_10k"] = np.mean([R[("R", b, a, r)]["seconds"] for b in bugs for r in range(5)])
        res.append(row)
    for m in ("apmc", "apfd"):
        for row, ph in zip(res, holm([r[m + "_p"] for r in res])):
            row[m + "_holm"] = ph
    for row in res:
        lo, hi = row["apfd_ci"]
        row["equiv"] = -MARGIN < lo and hi < MARGIN

    # reference prioritizers on the same faults
    ref = {}
    for g, bugs in (("other", groups["other"]), ("closure", groups["closure"])):
        for t in ("AdditionalGreedy", "Random"):
            ref[(g, t)] = {m: np.mean([fault_mean(NS, "B", b, t, m, range(30)) for b in bugs])
                           for m in ("apmc", "apfd")}

    # ---- LaTeX: changes with CIs
    def get(g, bud, a):
        return next(r for r in res if r["group"] == g and r["budget"] == bud and r["algo"] == a)

    def cell(r, m):
        star = "$^{*}$" if r[m + "_holm"] < 0.05 else ""
        lo, hi = r[m + "_ci"]
        return f"{f3(r[m])}{star} [{f3(lo)}, {f3(hi)}]"

    t1 = ["\\begin{tabular}{@{}lllll@{}}", "\\toprule",
          " & \\multicolumn{2}{c}{Other projects (%d faults)} & \\multicolumn{2}{c}{Closure (%d faults)} \\\\"
          % (len(groups["other"]), len(groups["closure"])),
          "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
          "Technique & APMC change & APFD change & APMC change & APFD change \\\\", "\\midrule"]
    for a in ALGOS:
        o, c = get("other", 50_000, a), get("closure", 50_000, a)
        t1.append(f"{LABEL.get(a, a)} & {cell(o, 'apmc')} & {cell(o, 'apfd')} & {cell(c, 'apmc')} & "
                  f"{cell(c, 'apfd')} \\\\")
    t1.append("\\midrule")
    for a in ("GWO", "DE"):
        c = get("closure", 100_000, a)
        t1.append(f"{a}, 100,000 & & & {cell(c, 'apmc')} & {cell(c, 'apfd')} \\\\")
    t1 += ["\\bottomrule", "\\end{tabular}", ""]
    (pdir / "tables" / "budget_change.tex").write_text("\n".join(t1), encoding="utf-8")

    # ---- LaTeX: levels on Closure
    t2 = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
          " & \\multicolumn{3}{c}{APMC} & \\multicolumn{3}{c}{APFD} \\\\",
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
          "Technique & 10,000 & 50,000 & 100,000 & 10,000 & 50,000 & 100,000 \\\\", "\\midrule"]
    for a in ALGOS:
        c = get("closure", 50_000, a)
        h = get("closure", 100_000, a) if a in ("GWO", "DE") else None
        t2.append(f"{LABEL.get(a, a)} & {c['apmc_10k']:.3f} & {c['apmc_big']:.3f} & "
                  f"{h['apmc_big']:.3f} & " if h else
                  f"{LABEL.get(a, a)} & {c['apmc_10k']:.3f} & {c['apmc_big']:.3f} & -- & ")
        t2[-1] += (f"{c['apfd_10k']:.3f} & {c['apfd_big']:.3f} & {h['apfd_big']:.3f} \\\\" if h else
                   f"{c['apfd_10k']:.3f} & {c['apfd_big']:.3f} & -- \\\\")
    t2.append("\\midrule")
    for t, lab in (("AdditionalGreedy", "Additional greedy"), ("Random", "Random")):
        v = ref[("closure", t)]
        t2.append(f"{lab} & \\multicolumn{{3}}{{c}}{{{v['apmc']:.3f}}} & "
                  f"\\multicolumn{{3}}{{c}}{{{v['apfd']:.3f}}} \\\\")
    t2 += ["\\bottomrule", "\\end{tabular}", ""]
    (pdir / "tables" / "budget_closure.tex").write_text("\n".join(t2), encoding="utf-8")

    # ---- markdown summary
    md = ["# Budget experiment", "",
          f"B50 faults: other {len(groups['other'])}, Closure {len(groups['closure'])}; "
          f"B100 Closure faults: {len(b100_bugs)}", "",
          "Change = larger budget minus 10,000 (paired by fault, algorithm, run); unit = fault; Holm over 18.", "",
          "| group | budget | algo | APMC 10k | APMC big | APMC chg [CI] | p Holm | APFD 10k | APFD big | "
          "APFD chg [CI] | p Holm | equiv +-0.05 | sec 10k | sec big |",
          "|" + "---|" * 14]
    for r in res:
        md.append(f"| {r['group']} | {r['budget']} | {r['algo']} | {r['apmc_10k']:.4f} | {r['apmc_big']:.4f} | "
                  f"{r['apmc']:+.4f} [{r['apmc_ci'][0]:+.4f}, {r['apmc_ci'][1]:+.4f}] | {r['apmc_holm']:.3g} | "
                  f"{r['apfd_10k']:.4f} | {r['apfd_big']:.4f} | "
                  f"{r['apfd']:+.4f} [{r['apfd_ci'][0]:+.4f}, {r['apfd_ci'][1]:+.4f}] | {r['apfd_holm']:.3g} | "
                  f"{'yes' if r['equiv'] else 'no'} | {r['sec_10k']:.1f} | {r['sec_big']:.1f} |")
    md += ["", "## Reference prioritizers on the same faults (mean of 30 runs)", "",
           "| group | technique | APMC | APFD |", "|---|---|---|---|"]
    for (g, t), v in ref.items():
        md.append(f"| {g} | {t} | {v['apmc']:.4f} | {v['apfd']:.4f} |")

    # gap to additional greedy on Closure, per budget, for every algorithm (descriptive)
    md += ["", "## Closure: algorithm minus additional greedy (APFD), per fault mean, 95% CI", "",
           "| algo | 10k | 50k | 100k |", "|---|---|---|---|"]
    ag = {b: fault_mean(NS, "B", b, "AdditionalGreedy", "apfd", range(30)) for b in groups["closure"]}
    for a in ALGOS:
        cells = []
        for D, ph, bugs in ((R, "R", groups["closure"]), (Bx, "B50", groups["closure"]),
                            (Bx, "B100", b100_bugs)):
            if ph == "B100" and a not in ("GWO", "DE"):
                cells.append("--")
                continue
            d = np.array([fault_mean(D, ph, b, a, "apfd") - ag[b] for b in bugs])
            lo, hi = boot_ci(d)
            cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        md.append(f"| {a} | " + " | ".join(cells) + " |")

    # Does the comparison with random search change at 50,000? (other + Closure together)
    md += ["", "## Algorithm minus random search (APFD) on all B50 faults, 10k vs 50k", "",
           "| algo | 10k [CI] | 50k [CI] |", "|---|---|---|"]
    allb = groups["other"] + groups["closure"]
    for a in ALGOS[1:]:
        cells = []
        for D, ph in ((R, "R"), (Bx, "B50")):
            d = np.array([fault_mean(D, ph, b, a, "apfd") - fault_mean(D, ph, b, "RandomSearch", "apfd")
                          for b in allb])
            lo, hi = boot_ci(d)
            cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        md.append(f"| {a} | " + " | ".join(cells) + " |")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
