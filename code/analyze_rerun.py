"""Analysis of the 346-fault rerun (search algorithms) together with the baselines of the
first run. Written on 7 Dec 2026 while the rerun was still running (only to test it on
partial data); the analysis plan below was fixed before the final results were seen.

Usage: python -I analyze_rerun.py <rerun_dir> <paper_dir> <full_results_dir>

Plan
  * Per fault: mean over runs (baselines 30 runs, search algorithms 5 runs).
  * Friedman test over the 346 faults + mean ranks + Nemenyi critical difference.
  * One Holm family of Wilcoxon signed-rank tests: each search algorithm vs Random and
    vs Additional Greedy; each other search algorithm vs Random Search; each
    metaphor-based vs each classical algorithm. Effect sizes: Vargha-Delaney A12 and
    the mean paired difference with a 95% bootstrap CI over faults.
  * Equivalence margin for APFD fixed in advance: +-0.05. A CI inside the margin is
    read as "practically equivalent"; a CI crossing it as inconclusive.
  * Same analysis for APMC (search objective). Times: medians per project.
  * Ordering similarity (Kendall tau, runs 0-4) and convergence curves.
  * Exploratory: per-fault Spearman correlation of APMC and APFD over search runs.
  * Effect of the tie-breaking change: rerun vs first run on the 100 faults of the
    first sample.
Budget and seeding tables are not recomputed (phases C and S were not rerun).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# argument order matches analyze.py (results_dir, paper_dir), which reads sys.argv on import;
# sys.argv is not modified, so pool workers (spawned on Windows) re-import this module cleanly
RERUN, PAPER, FULL = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402  (statistics, table writer and plot style)

plt = A.plt
BASE = ["Random", "TotalGreedy", "AdditionalGreedy"]
SEARCH = ["RandomSearch"] + A.CLASSICAL + A.METAPHOR
TECHS = BASE + SEARCH
LABEL = {"Random": "Random", "TotalGreedy": "Total greedy", "AdditionalGreedy": "Additional greedy",
         "RandomSearch": "Random search"}
COL = {**{t: A.FAMILY_COLOR["base"] for t in BASE + ["RandomSearch"]},
       **{t: A.FAMILY_COLOR["classical"] for t in A.CLASSICAL},
       **{t: A.FAMILY_COLOR["metaphor"] for t in A.METAPHOR}}
MARGIN = 0.05
out: list[str] = []


def lab(t):
    return LABEL.get(t, t)


def say(s=""):
    out.append(s)


def load(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((d / "parts").glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    df = pd.DataFrame(rows).drop_duplicates("key")
    df["project"] = df.bug.str.split("_").str[0]
    return df


def cell(d):
    m, lo, hi = A.boot_ci(d)
    m = 0.0 if abs(m) < 5e-4 else m
    return m, lo, hi, f"${m:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"


def analyse(metric, mat, per_proj):
    ranks, chi, p, cd = A.friedman_nemenyi(mat)
    say(f"## {metric.upper()} on {len(mat)} faults")
    say(f"Friedman chi2={chi:.1f}, p={p:.2e}; Nemenyi CD={cd:.3f}")
    say("Mean ranks: " + ", ".join(f"{t} {r:.2f}" for t, r in ranks.items()))
    say("Means: " + ", ".join(f"{t} {mat[t].mean():.4f}" for t in TECHS))
    pairs = ([(s, "Random") for s in SEARCH] + [(s, "AdditionalGreedy") for s in SEARCH]
             + [(s, "RandomSearch") for s in SEARCH[1:]]
             + [(m, c) for m in A.METAPHOR for c in A.CLASSICAL])
    pw = A.pairwise(mat, pairs)
    for _, r in pw.iterrows():
        m, lo, hi, _ = cell(mat[r.A] - mat[r.B])
        eq = ""
        if metric == "apfd":
            eq = " EQUIV" if (lo > -MARGIN and hi < MARGIN) else " inconclusive" if (
                lo < 0 < hi) else ""
        say(f"- {r.A} - {r.B}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}], A12={r.A12:.3f} ({r.magnitude}), "
            f"p_holm={r.p_holm:.2e}{eq}")
    say()

    # main table: mean per project, overall mean, median, rank
    cols = list(per_proj.columns)
    best = mat.mean().max()
    tl = [r"\begin{tabular}{l" + "r" * (len(cols) + 3) + "}", r"\toprule",
          "Technique & " + " & ".join(cols) + r" & Mean & Median & Rank \\", r"\midrule"]
    for t in TECHS:
        if t in ("RandomSearch", "GA", "GWO"):
            tl.append(r"\midrule")
        mean_s = f"{mat[t].mean():.3f}"
        if np.isclose(mat[t].mean(), best):
            mean_s = r"\textbf{" + mean_s + "}"
        tl.append(f"{lab(t)} & " + " & ".join(f"{per_proj.loc[t, c]:.3f}" for c in cols)
                  + f" & {mean_s} & {mat[t].median():.3f} & {ranks[t]:.2f} \\\\")
    tl += [r"\bottomrule", r"\end{tabular}"]
    A.write_tab(f"{metric}_main", "\n".join(tl))

    # differences table with CI, A12 and Holm p
    refs = ["Random", "RandomSearch", "AdditionalGreedy"]
    tl = [r"\begin{tabular}{l" + "l" * len(refs) + "}", r"\toprule",
          "Technique & " + " & ".join(f"vs.\\ {lab(r)}" for r in refs) + r" \\", r"\midrule"]
    for s in SEARCH:
        cells = []
        for ref in refs:
            if s == ref:
                cells.append("--")
                continue
            r = pw[(pw.A == s) & (pw.B == ref)].iloc[0]
            cells.append(cell(mat[s] - mat[ref])[3] + f" {A.fmt_p(r.p_holm)}")
        tl.append(f"{lab(s)} & " + " & ".join(cells) + r" \\")
    tl += [r"\bottomrule", r"\end{tabular}"]
    A.write_tab(f"{metric}_diff", "\n".join(tl))

    if metric == "apfd":                                  # A12 table (requested by review)
        tl = [r"\begin{tabular}{lrrr}", r"\toprule",
              r"Technique & vs.\ Random & vs.\ Random search & vs.\ Additional greedy \\", r"\midrule"]
        for s in SEARCH:
            v = []
            for ref in refs:
                if s == ref:
                    v.append("--")
                else:
                    r = pw[(pw.A == s) & (pw.B == ref)].iloc[0]
                    v.append(f"{r.A12:.2f} ({r.magnitude[0]})")
            tl.append(f"{lab(s)} & " + " & ".join(v) + r" \\")
        tl += [r"\bottomrule", r"\end{tabular}"]
        A.write_tab("apfd_a12", "\n".join(tl))

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bp = ax.boxplot([mat[t].values for t in TECHS], widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=A.INK, linewidth=1.2),
                    whiskerprops=dict(color=A.INK2, linewidth=0.8), capprops=dict(color=A.INK2, linewidth=0.8))
    for patch, t in zip(bp["boxes"], TECHS):
        patch.set_facecolor(COL[t])
        patch.set_alpha(0.85 if t != "RandomSearch" else 0.45)
        patch.set_edgecolor(A.INK2)
        patch.set_linewidth(0.6)
    ax.set_xticks(range(1, len(TECHS) + 1))
    ax.set_xticklabels([lab(t) for t in TECHS], rotation=30, ha="right")
    ax.set_ylabel(f"{metric.upper()} (mean over runs, per fault)", fontsize=8, color=A.INK2)
    A.style_axes(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=A.FAMILY_COLOR[k], label=v) for k, v in
                       [("base", "Baseline"), ("classical", "Classical metaheuristic"),
                        ("metaphor", "Metaphor-based metaheuristic")]],
              fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    A.save(fig, f"{metric}_box")
    return pw, ranks


def main():
    full, rr = load(FULL), load(RERUN)
    B = full[full.phase == "B"]
    M = full[full.phase == "M"]
    sample = json.loads((FULL / "design.json").read_text())["main_bugs"]
    R = rr[rr.phase == "R"]
    say("# Rerun analysis summary (auto-generated by analyze_rerun.py)")
    say(f"Rerun records: {len(R)}; runs per fault and algorithm: "
        f"{R.groupby(['bug', 'technique']).size().describe()[['min', 'max']].to_dict()}; "
        f"budget errors: {int((R.evals != R.budget).sum())}")
    comb = pd.concat([B, R])
    mats = {}
    for metric in ("apfd", "apmc"):
        mat = comb.groupby(["bug", "technique"])[metric].mean().unstack()[TECHS].dropna()
        per = comb[comb.bug.isin(mat.index)].groupby(["technique", "project"])[metric].mean().unstack()
        per = per[["Chart", "Closure", "Lang", "Math", "Time"]]
        mats[metric] = mat
        analyse(metric, mat, per)
    mat = mats["apfd"]

    say("## Per-project APFD differences (search - Additional Greedy, search - Random)")
    proj = mat.index.str.split("_").str[0]
    for s in SEARCH:
        say(f"- {s}: " + "; ".join(
            f"{p} AG {cell((mat[s] - mat.AdditionalGreedy)[proj == p])[0]:+.3f} / "
            f"Rnd {cell((mat[s] - mat.Random)[proj == p])[0]:+.3f}" for p in sorted(set(proj))))
    say()

    say("## Sample check: Additional Greedy - Random APFD, first-run sample vs other faults")
    d = mat.AdditionalGreedy - mat.Random
    for nm, x in (("sample 100", d[d.index.isin(sample)]), ("other", d[~d.index.isin(sample)])):
        m, lo, hi = A.boot_ci(x)
        say(f"- {nm}: n={len(x)} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    say()

    say("## Tie-breaking change: rerun (random ties, 5 runs) - first run (suite order, 30 runs), 100 faults")
    tl = [r"\begin{tabular}{lll}", r"\toprule", r"Technique & APMC change & APFD change \\", r"\midrule"]
    for s in A.CLASSICAL + A.METAPHOR:
        c = []
        for metric in ("apmc", "apfd"):
            new = R[(R.technique == s) & R.bug.isin(sample)].groupby("bug")[metric].mean()
            old = M[M.technique == s].groupby("bug")[metric].mean()
            dd = (new - old).dropna()
            m, lo, hi, txt = cell(dd)
            c.append(txt)
            say(f"- {s} {metric}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={len(dd)})")
        tl.append(f"{s} & " + " & ".join(c) + r" \\")
    tl += [r"\bottomrule", r"\end{tabular}"]
    A.write_tab("tiebreak_effect", "\n".join(tl))
    say()

    tt = comb.groupby(["technique", "project"]).seconds.median().unstack()[["Chart", "Closure", "Lang", "Math", "Time"]]
    tl = [r"\begin{tabular}{lrrrrr}", r"\toprule", "Technique & " + " & ".join(tt.columns) + r" \\", r"\midrule"]
    for t in TECHS:
        tl.append(f"{lab(t)} & " + " & ".join(f"{v:.2f}" for v in tt.loc[t]) + r" \\")
    tl += [r"\bottomrule", r"\end{tabular}"]
    A.write_tab("time", "\n".join(tl))
    say("## Median seconds per run by project")
    say(tt.round(2).to_string())
    ratio = (tt.loc[SEARCH[1:]] / tt.loc["AdditionalGreedy"])
    say(f"Search / Additional Greedy time ratio: min {ratio.values.min():.0f}, max {ratio.values.max():.0f}")
    say()

    # ordering similarity
    from tcp.kendall_util import kendall_bug
    dirs = {t: str(FULL / "orders" / "B") if t in BASE else str(RERUN / "orders" / "R") for t in TECHS}
    with Pool(7) as pool:
        kb = list(mat.index)
        if "--quick" in sys.argv:                     # code test only: a few small faults
            kb = [b for b in kb if not b.startswith("Closure")][:12]
        res = pool.map(kendall_bug, [(b, dirs, 5) for b in kb], chunksize=4)
    K = pd.DataFrame(np.nan, index=TECHS, columns=TECHS)
    for (a, b) in combinations(TECHS, 2):
        v = [r[0][(a, b)] for r in res if (a, b) in r[0]]
        K.loc[a, b] = K.loc[b, a] = np.mean(v)
    for t in TECHS:
        K.loc[t, t] = np.mean([r[1][t] for r in res if t in r[1]])
    K.to_csv(RERUN / "kendall.csv")
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = ax.imshow(K.values.astype(float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(TECHS)))
    ax.set_yticks(range(len(TECHS)))
    ax.set_xticklabels([lab(t) for t in TECHS], rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([lab(t) for t in TECHS], fontsize=7)
    for i in range(len(TECHS)):
        for j in range(len(TECHS)):
            v = float(K.values[i, j])
            ax.text(j, i, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=5.5,
                    color="white" if v > 0.6 else A.INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("Mean Kendall $\\tau$", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    A.save(fig, "kendall")
    say("## Kendall tau, different runs of the same technique (diagonal)")
    say(", ".join(f"{t} {K.loc[t, t]:.3f}" for t in TECHS))
    say("## Kendall tau with Additional Greedy: " + ", ".join(f"{t} {K.loc[t, 'AdditionalGreedy']:.3f}"
                                                            for t in SEARCH))
    off = K.loc[SEARCH, SEARCH].values[~np.eye(len(SEARCH), dtype=bool)]
    say(f"Between different search algorithms: min {off.min():.3f}, max {off.max():.3f}")
    say()

    # convergence
    ag = B[B.technique == "AdditionalGreedy"].groupby("bug").apmc.mean()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ends = []
    grid = np.linspace(0, 1, 21)[1:]
    for t in SEARCH:
        sub = R[R.technique == t]
        ys = np.array([np.interp(grid, h[:, 0] / b, h[:, 1] / ag[g])
                       for h, b, g in ((np.array(r["hist"], float), r["budget"], r["bug"])
                                       for _, r in sub.iterrows()) if len(h)])
        y = ys.mean(axis=0)
        ls = ":" if t == "RandomSearch" else "-" if t in A.CLASSICAL else "--"
        ax.plot(grid, y, ls, color=COL[t], linewidth=1.6)
        ends.append([y[-1], lab(t)])
        say(f"- convergence {t}: 10% {y[1]:.4f}, 50% {y[9]:.4f}, 100% {y[-1]:.4f}")
    ax.axhline(1.0, color=A.INK, linewidth=0.8)
    ax.text(0.01, 1.003, "Additional greedy", fontsize=7, color=A.INK2, va="bottom")
    ax.set_xlabel("Fraction of evaluation budget used", fontsize=8, color=A.INK2)
    ax.set_ylabel("Best APMC / Additional greedy APMC", fontsize=8, color=A.INK2)
    A.style_axes(ax)
    ends.sort()
    y_prev = -1.0
    for y, t in ends:
        y_lab = max(y, y_prev + 0.0075)
        ax.text(1.012, y_lab, t, fontsize=6.5, color=A.INK2, va="center")
        y_prev = y_lab
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=A.FAMILY_COLOR["base"], ls=":", label="Random search"),
                       Line2D([], [], color=A.FAMILY_COLOR["classical"], label="Classical"),
                       Line2D([], [], color=A.FAMILY_COLOR["metaphor"], ls="--", label="Metaphor-based")],
              fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95))
    fig.tight_layout()
    A.save(fig, "convergence")
    say()

    rho = R.groupby("bug").apply(lambda d: stats.spearmanr(d.apmc, d.apfd).statistic
                                 if d.apfd.nunique() > 1 else np.nan, include_groups=False).dropna()
    m, lo, hi = A.boot_ci(rho)
    say("## Exploratory: per-fault Spearman rho(APMC, APFD) over all search runs (40 per fault)")
    say(f"n={len(rho)}, mean={m:+.3f} [{lo:+.3f}, {hi:+.3f}], positive in {(rho > 0).mean():.0%}")
    say("By project: " + ", ".join(f"{k} {v:+.3f}" for k, v in
                                   rho.groupby(rho.index.str.split('_').str[0]).mean().items()))
    (RERUN / "analysis_summary_rerun.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
