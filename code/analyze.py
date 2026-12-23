"""Statistical analysis of the full experiment -> LaTeX tables, PDF figures, summary.

Usage: python -I analyze.py <results_dir> <paper_dir>
  results_dir : folder with parts/*.jsonl, orders/, design.json
  paper_dir   : Paper_TCP folder; writes tables/*.tex and figures/*.pdf there,
                and analysis_summary.md next to the results.

All numbers in the paper's results section must come from this script.
Works on partial results (reports what is available).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(sys.argv[1])
PAPER = Path(sys.argv[2])
TAB = PAPER / "tables"
FIG = PAPER / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

BASE = ["Random", "TotalGreedy", "AdditionalGreedy"]
CLASSICAL = ["GA", "PSO", "DE"]
METAPHOR = ["GWO", "WOA", "HHO", "AO"]
ORDER = BASE + CLASSICAL + METAPHOR
LABEL = {"Random": "Random", "TotalGreedy": "Total greedy",
         "AdditionalGreedy": "Additional greedy"}
# Colour by technique family (validated default palette, slots 1-2 + neutral)
FAMILY_COLOR = {"base": "#8a8985", "classical": "#2a78d6", "metaphor": "#eb6834"}
INK, INK2 = "#0b0b0b", "#52514e"


def family(t):
    return "base" if t in BASE else "classical" if t in CLASSICAL else "metaphor"


def lab(t):
    return LABEL.get(t, t)


# ---------------------------------------------------------------- loading
def load() -> pd.DataFrame:
    rows = []
    for f in sorted((RES / "parts").glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    df = pd.DataFrame(rows).drop_duplicates("key")
    df["project"] = df["bug"].str.split("_").str[0]
    return df


# ---------------------------------------------------------------- statistics
def a12(x, y):
    """Vargha-Delaney A12: P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def a12_mag(a):
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def friedman_nemenyi(mat: pd.DataFrame):
    """mat: rows = faults (blocks), cols = techniques. Higher is better."""
    ranks = mat.rank(axis=1, ascending=False).mean()
    chi, p = stats.friedmanchisquare(*[mat[c].values for c in mat.columns])
    k, n = mat.shape[1], mat.shape[0]
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return ranks.sort_values(), chi, p, cd


def pairwise(mat: pd.DataFrame, pairs):
    out = []
    for a, b in pairs:
        x, y = mat[a].values, mat[b].values
        if np.allclose(x, y):
            p = 1.0
        else:
            p = stats.wilcoxon(x, y, zero_method="zsplit").pvalue
        e = a12(x, y)
        out.append([a, b, p, e, a12_mag(e)])
    res = pd.DataFrame(out, columns=["A", "B", "p", "A12", "magnitude"])
    res["p_holm"] = holm(res["p"].values)
    return res


def boot_ci(d, n=10_000, seed=2026):
    """Mean of paired differences with a percentile bootstrap 95% CI over faults."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- outputs
summary: list[str] = []


def say(s=""):
    summary.append(s)


def write_tab(name, body):
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")


def save(fig, name):
    """Vector PDF for the paper, plus a PNG preview next to the results."""
    fig.savefig(FIG / f"{name}.pdf")
    prev = RES / "previews"
    prev.mkdir(exist_ok=True)
    fig.savefig(prev / f"{name}.png", dpi=160)
    plt.close(fig)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    df = load()
    design = json.loads((RES / "design.json").read_text())
    main_bugs = design["main_bugs"]
    say("# Analysis summary (auto-generated by analyze.py)")
    say(f"Results loaded: {len(df)} runs. By phase: "
        + ", ".join(f"{k}={v}" for k, v in df.phase.value_counts().sort_index().items()))
    say()

    B = df[df.phase == "B"]
    M = df[df.phase == "M"]

    # ---------------- sample representativeness (baselines, sample vs all)
    if len(B):
        bmean = B.groupby(["bug", "technique"]).apfd.mean().unstack()
        say("## Sample representativeness (baseline APFD, sampled 100 vs all faults)")
        for t in BASE:
            if t in bmean:
                allv = bmean[t].dropna()
                smp = allv[allv.index.isin(main_bugs)]
                if len(smp) > 5:
                    p = stats.mannwhitneyu(smp, allv[~allv.index.isin(main_bugs)]).pvalue
                    say(f"- {t}: mean sample={smp.mean():.4f} (n={len(smp)}), "
                        f"all={allv.mean():.4f} (n={len(allv)}), Mann-Whitney p={p:.3f}")
        say()

    # ---------------- RQ1: baselines on all 346 faults (3 comparisons, own Holm family)
    if len(B):
        for metric in ["apfd", "apmc"]:
            bm = B.groupby(["bug", "technique"])[metric].mean().unstack()[BASE].dropna()
            say(f"## RQ1 baselines, {metric.upper()}, all {len(bm)} faults")
            say("Means: " + ", ".join(f"{t} {bm[t].mean():.4f}" for t in BASE))
            pwb = pairwise(bm, [("AdditionalGreedy", "Random"), ("AdditionalGreedy", "TotalGreedy"),
                                ("TotalGreedy", "Random")])
            for _, r in pwb.iterrows():
                m, lo, hi = boot_ci(bm[r.A] - bm[r.B])
                say(f"- {r.A} - {r.B}: mean diff={m:+.4f} [{lo:+.4f}, {hi:+.4f}], "
                    f"A12={r.A12:.3f} ({r.magnitude}), p_holm={r.p_holm:.2e}")
            say()

    # ---------------- RQ1: per-fault means on the 100 sampled faults
    comb = pd.concat([B[B.bug.isin(main_bugs)], M])
    techs = [t for t in ORDER if t in set(comb.technique)]
    for metric in ["apfd", "apmc"]:
        mat = comb.groupby(["bug", "technique"])[metric].mean().unstack()[techs].dropna()
        if len(mat) < 5 or len(techs) < 3:
            say(f"## RQ1 ({metric.upper()}): not enough complete faults yet ({len(mat)})")
            continue
        ranks, chi, p, cd = friedman_nemenyi(mat)
        say(f"## RQ1 {metric.upper()} on {len(mat)} faults with all techniques")
        say(f"Friedman chi2={chi:.1f}, p={p:.2e}; Nemenyi CD={cd:.3f}")
        say("Mean ranks (1 = best): " + ", ".join(f"{t} {r:.2f}" for t, r in ranks.items()))
        pairs = [(m, "AdditionalGreedy") for m in CLASSICAL + METAPHOR if m in mat] + \
                [(m, "Random") for m in CLASSICAL + METAPHOR if m in mat] + \
                [(a, c) for a in METAPHOR for c in CLASSICAL if a in mat and c in mat]
        pw = pairwise(mat, pairs)
        for _, r in pw.iterrows():
            say(f"- {r.A} vs {r.B}: A12={r.A12:.3f} ({r.magnitude}), p_holm={r.p_holm:.2e}")
        say()

        # paired mean differences with bootstrap CIs (effect-size view of the comparison)
        say(f"Mean {metric.upper()} differences, 95% bootstrap CI over faults")
        cl = [r"\begin{tabular}{lrr}", r"\toprule",
              r"Technique & vs.\ Random & vs.\ Additional greedy \\", r"\midrule"]
        for t in CLASSICAL + METAPHOR:
            if t in mat:
                cells = []
                for ref in ("Random", "AdditionalGreedy"):
                    m, lo, hi = boot_ci(mat[t] - mat[ref])
                    m = 0.0 if abs(m) < 5e-4 else m
                    cells.append(f"${m:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]")
                    say(f"- {t} - {ref}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                cl.append(f"{t} & " + " & ".join(cells) + r" \\")
        cl += [r"\bottomrule", r"\end{tabular}"]
        write_tab(f"rq1_{metric}_diff", "\n".join(cl))
        say()

        # table: mean (median) per technique and project
        per = comb[comb.bug.isin(mat.index)].groupby(["technique", "project"])[metric].mean().unstack()
        overall = mat.mean()
        med = mat.median()
        cols = list(per.columns)
        lines = [r"\begin{tabular}{l" + "r" * (len(cols) + 3) + "}", r"\toprule",
                 "Technique & " + " & ".join(cols) + r" & Mean & Median & Rank \\", r"\midrule"]
        best = overall.max()
        for t in techs:
            if t in (CLASSICAL[0], METAPHOR[0]):
                lines.append(r"\midrule")
            vals = " & ".join(f"{per.loc[t, c]:.3f}" for c in cols)
            mean_s = f"{overall[t]:.3f}"
            if np.isclose(overall[t], best):
                mean_s = r"\textbf{" + mean_s + "}"
            lines.append(f"{lab(t)} & {vals} & {mean_s} & {med[t]:.3f} & {ranks[t]:.2f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write_tab(f"rq1_{metric}", "\n".join(lines))

        # table: pairwise
        pl = [r"\begin{tabular}{llrrl}", r"\toprule",
              r"Technique A & Technique B & $p_{\mathrm{Holm}}$ & $\hat{A}_{12}$ & Magnitude \\",
              r"\midrule"]
        for _, r in pw.iterrows():
            pl.append(f"{lab(r.A)} & {lab(r.B)} & {fmt_p(r.p_holm)} & {r.A12:.3f} & {r.magnitude} \\\\")
        pl += [r"\bottomrule", r"\end{tabular}"]
        write_tab(f"rq1_{metric}_pairwise", "\n".join(pl))

        # figure: box plots per technique
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        data = [mat[t].values for t in techs]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, linewidth=1.2),
                        whiskerprops=dict(color=INK2, linewidth=0.8),
                        capprops=dict(color=INK2, linewidth=0.8))
        for patch, t in zip(bp["boxes"], techs):
            patch.set_facecolor(FAMILY_COLOR[family(t)])
            patch.set_alpha(0.85)
            patch.set_edgecolor(INK2)
            patch.set_linewidth(0.6)
        ax.set_xticks(range(1, len(techs) + 1))
        ax.set_xticklabels([lab(t) for t in techs], rotation=30, ha="right")
        ax.set_ylabel(f"{metric.upper()} (mean over runs, per fault)", fontsize=8, color=INK2)
        style_axes(ax)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=FAMILY_COLOR[k], label=v) for k, v in
                           [("base", "Non-search baseline"), ("classical", "Classical metaheuristic"),
                            ("metaphor", "Metaphor-based metaheuristic")]],
                  fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout()
        save(fig, f"rq1_{metric}_box")

    # ---------------- RQ2: time
    if len(comb):
        t = comb.groupby(["technique", "project"]).seconds.median().unstack()
        tl = [r"\begin{tabular}{l" + "r" * len(t.columns) + "}", r"\toprule",
              "Technique & " + " & ".join(t.columns) + r" \\", r"\midrule"]
        for tech in techs:
            if tech in t.index:
                tl.append(f"{lab(tech)} & " + " & ".join(f"{v:.2f}" for v in t.loc[tech]) + r" \\")
        tl += [r"\bottomrule", r"\end{tabular}"]
        write_tab("rq2_time", "\n".join(tl))
        say("## RQ2 median seconds per run (sampled faults)")
        say(comb.groupby("technique").seconds.median().reindex(techs).round(3).to_string())
        say()

    # ---------------- RQ3: Kendall tau between orderings + convergence
    od = RES / "orders"
    if od.exists():
        taus, within = {}, {}
        for bug in main_bugs:
            prev = {}
            for run in range(5):
                orders = {}
                for t in techs:
                    ph = "B" if t in BASE else "M"
                    f = od / ph / f"{bug}__{t}__{run}.npy"
                    if f.exists():
                        o = np.load(f)
                        rank = np.empty(len(o), dtype=np.int64)
                        rank[o] = np.arange(len(o))
                        orders[t] = rank
                # same technique, consecutive runs: reference for the between-technique values
                for t, r_ in orders.items():
                    if t in prev:
                        within.setdefault(t, []).append(stats.kendalltau(prev[t], r_).statistic)
                prev = orders
                for a, b in combinations(orders, 2):
                    tau = stats.kendalltau(orders[a], orders[b]).statistic
                    taus.setdefault((a, b), []).append(tau)
        if taus:
            K = pd.DataFrame(np.eye(len(techs)), index=techs, columns=techs)
            for (a, b), v in taus.items():
                K.loc[a, b] = K.loc[b, a] = np.mean(v)
            for t in techs:                     # diagonal: different runs of one technique
                K.loc[t, t] = np.mean(within[t])
            K.to_csv(RES / "rq3_kendall.csv")
            fig, ax = plt.subplots(figsize=(4.8, 4.2))
            im = ax.imshow(K.values, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(techs)))
            ax.set_yticks(range(len(techs)))
            ax.set_xticklabels([lab(t) for t in techs], rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels([lab(t) for t in techs], fontsize=7)
            for i in range(len(techs)):
                for j in range(len(techs)):
                    v = K.values[i, j]
                    ax.text(j, i, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=6,
                            color="white" if v > 0.6 else INK)
            cb = fig.colorbar(im, ax=ax, fraction=0.046)
            cb.set_label("Mean Kendall $\\tau$", fontsize=7)
            cb.ax.tick_params(labelsize=7)
            fig.tight_layout()
            save(fig, "rq3_kendall")
            say("## RQ3 Kendall tau between different runs of the SAME technique")
            say(", ".join(f"{t} {np.mean(within[t]):.3f}" for t in techs))
            say("## RQ3 mean Kendall tau (selected)")
            for a, b in [("GWO", "WOA"), ("GWO", "PSO"), ("WOA", "PSO"), ("HHO", "DE"),
                         ("AO", "DE"), ("GA", "AdditionalGreedy"), ("GWO", "Random")]:
                if a in K and b in K:
                    say(f"- {a}-{b}: {K.loc[a, b]:.3f}")
            say()

    if len(M):
        # exploratory (added after seeing RQ1): within a fault, do search runs with
        # higher APMC also have higher APFD? One Spearman rho per fault.
        rho = M.groupby("bug").apply(lambda d: stats.spearmanr(d.apmc, d.apfd).statistic
                                     if d.apfd.nunique() > 1 else np.nan, include_groups=False).dropna()
        m, lo, hi = boot_ci(rho)
        say("## Exploratory: per-fault Spearman rho(APMC, APFD) over all metaheuristic runs")
        say(f"n={len(rho)}, mean={m:+.3f} [{lo:+.3f}, {hi:+.3f}], median={rho.median():+.3f}, "
            f"positive in {(rho > 0).mean():.0%}, |rho|>0.3 in {(rho.abs() > 0.3).mean():.0%}")
        say("By project: " + ", ".join(f"{k} {v:+.3f}" for k, v in
                                       rho.groupby(rho.index.str.split("_").str[0]).mean().items()))
        say()
        # convergence: best-so-far APMC normalised by Additional Greedy APMC of the same fault
        ag = B[B.technique == "AdditionalGreedy"].groupby("bug").apmc.mean()
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        ends = []
        for t in CLASSICAL + METAPHOR:
            sub = M[(M.technique == t) & M.bug.isin(ag.index)]
            if not len(sub):
                continue
            curves = []
            for _, r in sub.iterrows():
                h = np.array(r["hist"], float)  # r.hist would be the pandas method
                if len(h):
                    curves.append((h[:, 0] / r.budget, h[:, 1] / ag[r.bug]))
            if not curves:
                continue
            grid = np.linspace(0, 1, 21)[1:]
            ys = np.array([np.interp(grid, x, y) for x, y in curves])
            ls = "-" if t in CLASSICAL else "--"
            ax.plot(grid, ys.mean(axis=0), ls, color=FAMILY_COLOR[family(t)], linewidth=1.6,
                    label=t)
            ends.append([ys.mean(axis=0)[-1], t])
        ax.axhline(1.0, color=INK, linewidth=0.8)
        ax.text(0.01, 1.003, "Additional greedy", fontsize=7, color=INK2, va="bottom")
        ax.set_xlabel("Fraction of evaluation budget used", fontsize=8, color=INK2)
        ax.set_ylabel("Best APMC / Additional greedy APMC", fontsize=8, color=INK2)
        style_axes(ax)
        ends.sort()
        y_prev = -1.0
        for y, t in ends:                       # push labels apart so none overlap
            y_lab = max(y, y_prev + 0.0075)
            ax.text(1.012, y_lab, t, fontsize=6.5, color=INK2, va="center")
            y_prev = y_lab
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color=FAMILY_COLOR["classical"], label="Classical"),
                           Line2D([], [], color=FAMILY_COLOR["metaphor"], ls="--", label="Metaphor-based")],
                  fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95))
        fig.tight_layout()
        save(fig, "rq3_convergence")

    # ---------------- RQ4: budget sensitivity
    C = df[df.phase == "C"]
    if len(C):
        bugs10 = design["scaling_bugs"]
        m10 = M[M.bug.isin(bugs10) & (M.run < 10)]
        allc = pd.concat([C, m10])
        g = allc.groupby(["technique", "budget"]).agg(apmc=("apmc", "mean"), apfd=("apfd", "mean"))
        g.to_csv(RES / "rq4_budget.csv")
        bl = sorted(allc.budget.unique())
        tl = [r"\begin{tabular}{l" + "r" * (2 * len(bl)) + "}", r"\toprule",
              f" & \\multicolumn{{{len(bl)}}}{{c}}{{APMC}} & \\multicolumn{{{len(bl)}}}{{c}}{{APFD}} \\\\",
              "Technique & " + " & ".join([f"{b:,}" for b in bl] * 2) + r" \\", r"\midrule"]
        for t in CLASSICAL + METAPHOR:
            tl.append(f"{t} & " + " & ".join(f"{g.loc[(t, b), m]:.3f}" for m in ("apmc", "apfd")
                                             for b in bl) + r" \\")
        agr = B[(B.technique == "AdditionalGreedy") & B.bug.isin(bugs10)]
        tl += [r"\midrule", f"Additional greedy & \\multicolumn{{{len(bl)}}}{{c}}{{{agr.apmc.mean():.3f}}} & "
               f"\\multicolumn{{{len(bl)}}}{{c}}{{{agr.apfd.mean():.3f}}} \\\\", r"\bottomrule", r"\end{tabular}"]
        write_tab("rq4_budget", "\n".join(tl))
        say("## RQ4 budget sensitivity (10 faults, 10 runs)")
        say(g.round(4).to_string())
        agv = B[(B.technique == "AdditionalGreedy") & B.bug.isin(bugs10)]
        say(f"Additional greedy on same faults: APMC={agv.apmc.mean():.4f} APFD={agv.apfd.mean():.4f}")
        say()

    # ---------------- RQ5: seeding
    S = df[df.phase == "S"]
    if len(S):
        ag0 = B[(B.technique == "AdditionalGreedy") & (B.run == 0)].set_index("bug")
        S = S[S.bug.isin(ag0.index)].copy()
        S["d_apmc"] = S.apmc - S.bug.map(ag0.apmc)
        S["d_apfd"] = S.apfd - S.bug.map(ag0.apfd)
        r5 = S.groupby("technique").agg(
            improved=("d_apmc", lambda v: float((v > 1e-12).mean())),
            mean_d_apmc=("d_apmc", "mean"), mean_d_apfd=("d_apfd", "mean"),
            max_d_apmc=("d_apmc", "max"))
        r5.to_csv(RES / "rq5_seeding.csv")
        tl = [r"\begin{tabular}{lrrr}", r"\toprule",
              r"Technique & Runs improving APMC & Largest APMC gain & Mean APFD change \\", r"\midrule"]
        for t in CLASSICAL + METAPHOR:
            v = r5.loc[t]
            k = int(round(v.improved * (S.technique == t).sum()))
            tl.append(f"{t} & {k}/{(S.technique == t).sum()} & {v.max_d_apmc:.6f} & ${v.mean_d_apfd:+.6f}$ \\\\")
        tl += [r"\bottomrule", r"\end{tabular}"]
        write_tab("rq5_seeding", "\n".join(tl))
        say("## RQ5 seeded runs vs Additional greedy seed")
        say(r5.to_string())
        say()

    (RES / "analysis_summary.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
