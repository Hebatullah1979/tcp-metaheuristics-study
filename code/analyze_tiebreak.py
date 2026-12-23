"""Analysis of the controlled tie-breaking experiment (run_tiebreak.py).

Each suite-order task (phase T) is paired with the rerun task (phase R) for the same fault,
algorithm, run and algorithm seed; only the labelling of the tests differs (identity vs random
permutation per (fault, run)). Unit of analysis: the fault (mean over its 5 runs).
Reported per algorithm: mean change random - suite in APMC and APFD with a 95% bootstrap CI over
faults, Wilcoxon signed-rank test on the per-fault means with Holm correction over the eight
algorithms, and the median absolute per-run change in APFD. GA and Random Search decode
permutations directly, so for them ties cannot occur and the change measures only the noise from
relabelling (negative controls). We also check whether the main comparison against random
search changes when ties follow suite order.

Usage: python -I analyze_tiebreak.py <tiebreak_dir> <rerun_dir> <paper_dir> <out_md>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ALGOS = ["RandomSearch", "GA", "PSO", "DE", "GWO", "WOA", "HHO", "AO"]
LABEL = {"RandomSearch": "Random search"}
B = 10_000
RNG = np.random.default_rng(20261222)


def load(d: Path, phase: str) -> dict:
    out = {}
    for f in (d / "parts").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["phase"] == phase:
                out[(r["bug"], r["technique"], r["run"])] = r
    return out


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def per_fault(T, R, bugs, algo, metric):
    """Per-fault mean of random-minus-suite, plus per-run differences."""
    fault, runs = [], []
    for b in bugs:
        d = [R[(b, algo, r)][metric] - T[(b, algo, r)][metric] for r in range(5)]
        fault.append(np.mean(d))
        runs.extend(d)
    return np.array(fault), np.array(runs)


def fmt(v):
    return f"${v:+.3f}$".replace("+0.000", "+0.000").replace("-0.000", "-0.000")


def main():
    tdir, rdir, pdir, out_md = map(Path, sys.argv[1:5])
    T, R = load(tdir, "T"), load(rdir, "R")
    bugs = json.loads((tdir / "design.json").read_text())["bugs"]
    missing = [(b, a, r) for b in bugs for a in ALGOS for r in range(5)
               if (b, a, r) not in T or (b, a, r) not in R]
    assert not missing, f"{len(missing)} unpaired tasks, e.g. {missing[:3]}"
    clos = [b for b in bugs if b.startswith("Closure")]
    other = [b for b in bugs if not b.startswith("Closure")]

    rows, p_apfd = [], []
    for a in ALGOS:
        dm, _ = per_fault(T, R, bugs, a, "apmc")
        df, dr = per_fault(T, R, bugs, a, "apfd")
        p = wilcoxon(df).pvalue if np.any(df != 0) else 1.0
        p_apfd.append(p)
        rows.append(dict(algo=a, apmc=dm.mean(), apmc_ci=boot_ci(dm), apfd=df.mean(),
                         apfd_ci=boot_ci(df), p=p, med_abs=float(np.median(np.abs(dr))),
                         clos=per_fault(T, R, clos, a, "apfd")[0].mean(),
                         other=per_fault(T, R, other, a, "apfd")[0].mean(),
                         mean_T=np.mean([np.mean([T[(b, a, r)]["apfd"] for r in range(5)]) for b in bugs]),
                         mean_R=np.mean([np.mean([R[(b, a, r)]["apfd"] for r in range(5)]) for b in bugs])))
    for r, ph in zip(rows, holm(p_apfd)):
        r["p_holm"] = ph

    # Does the comparison with random search depend on the tie-breaking?
    vs_rs = []
    for a in ALGOS[1:]:
        res = {}
        for name, D in (("suite", T), ("random", R)):
            d = np.array([np.mean([D[(b, a, r)]["apfd"] - D[(b, "RandomSearch", r)]["apfd"]
                                   for r in range(5)]) for b in bugs])
            res[name] = (d.mean(), *boot_ci(d))
        vs_rs.append((a, res))

    # LaTeX table
    tex = ["\\begin{tabular}{lrlrlr}", "\\toprule",
           "Technique & \\multicolumn{2}{c}{APMC change} & \\multicolumn{2}{c}{APFD change} & "
           "Median $|\\Delta|$ \\\\",
           " & Mean & 95\\% CI & Mean & 95\\% CI & per run \\\\", "\\midrule"]
    for r in rows:
        star = "$^{*}$" if r["p_holm"] < 0.05 else ""
        tex.append(f"{LABEL.get(r['algo'], r['algo'])} & {fmt(r['apmc'])} & "
                   f"[{fmt(r['apmc_ci'][0])}, {fmt(r['apmc_ci'][1])}] & {fmt(r['apfd'])}{star} & "
                   f"[{fmt(r['apfd_ci'][0])}, {fmt(r['apfd_ci'][1])}] & {r['med_abs']:.3f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", ""]
    (pdir / "tables" / "tiebreak_effect.tex").write_text("\n".join(tex), encoding="utf-8")

    md = ["# Controlled tie-breaking experiment", "",
          f"Faults: {len(bugs)} ({len(clos)} Closure); paired tasks: {len(bugs) * len(ALGOS) * 5}", "",
          "Change = random relabelling (rerun) minus suite order (this experiment); unit = fault.", "",
          "| Algo | APMC chg [CI] | APFD chg [CI] | p | p Holm | median abs per run | Closure | other | "
          "mean APFD suite | mean APFD random |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['algo']} | {r['apmc']:+.4f} [{r['apmc_ci'][0]:+.4f}, {r['apmc_ci'][1]:+.4f}] | "
                  f"{r['apfd']:+.4f} [{r['apfd_ci'][0]:+.4f}, {r['apfd_ci'][1]:+.4f}] | {r['p']:.3g} | "
                  f"{r['p_holm']:.3g} | {r['med_abs']:.3f} | {r['clos']:+.4f} | {r['other']:+.4f} | "
                  f"{r['mean_T']:.4f} | {r['mean_R']:.4f} |")
    md += ["", "## Algorithm minus random search (APFD), under each tie-breaking", "",
           "| Algo | suite order [CI] | random [CI] |", "|---|---|---|"]
    for a, res in vs_rs:
        s, rr = res["suite"], res["random"]
        md.append(f"| {a} | {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}] | {rr[0]:+.4f} [{rr[1]:+.4f}, {rr[2]:+.4f}] |")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
