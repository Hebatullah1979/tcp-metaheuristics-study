"""Graphical Table of Contents figure for STVR (60 mm wide x 50 mm high).

Usage: python -I graphical_toc.py <rerun_dir> <full_dir> <paper_dir>
Mean APMC (search objective) vs mean APFD (real faults) per prioritizer on the 346 faults:
baselines from the first run (phase B), search algorithms from the rerun.
"""
import json
import sys
from pathlib import Path

RERUN, FULL, PAPER = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.argv = ["analyze.py", str(RERUN), str(PAPER)]
sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402
import pandas as pd  # noqa: E402

plt = A.plt
BASE = ["Random", "TotalGreedy", "AdditionalGreedy"]


def load(d):
    rows = []
    for f in sorted((d / "parts").glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return pd.DataFrame(rows).drop_duplicates("key")


full = load(FULL)
d = pd.concat([full[full.technique.isin(BASE)], load(RERUN)])
m = d.groupby(["bug", "technique"])[["apmc", "apfd"]].mean().groupby("technique").mean()


def colour(t):
    if t in A.CLASSICAL:
        return A.FAMILY_COLOR["classical"]
    if t in A.METAPHOR:
        return A.FAMILY_COLOR["metaphor"]
    return A.FAMILY_COLOR["base"]


fig, ax = plt.subplots(figsize=(60 / 25.4, 50 / 25.4))
for t in m.index:
    ax.scatter(m.apmc[t], m.apfd[t], s=16, color=colour(t), edgecolor="white", linewidth=0.5, zorder=3)
for t, txt, dx, dy in [("Random", "Random", 0.0, -0.013), ("GWO", "GWO", 0.0, -0.013),
                       ("AdditionalGreedy", "Additional greedy", -0.03, 0.008)]:
    ax.text(m.apmc[t] + dx, m.apfd[t] + dy, txt, fontsize=5.5, color=A.INK, ha="center")
ax.set_xlim(0.76, 1.0)
ax.set_ylim(0.5, 0.7)
ax.set_xlabel("Coverage score (APMC)", fontsize=6, color=A.INK2)
ax.set_ylabel("Fault detection (APFD)", fontsize=6, color=A.INK2)
A.style_axes(ax)
ax.tick_params(labelsize=5.5)
for k, (key, label) in enumerate([("base", "Baseline"), ("classical", "Classical search"),
                                  ("metaphor", "Metaphor-based search")]):
    ax.text(0.03, 0.95 - 0.07 * k, "● " + label, fontsize=5, color=A.FAMILY_COLOR[key],
            transform=ax.transAxes, va="top")
fig.tight_layout(pad=0.4)
out = PAPER / "graphical_toc"
out.mkdir(exist_ok=True)
fig.savefig(out / "graphical_toc.pdf")
fig.savefig(out / "graphical_toc.png", dpi=600)
text = ("Do search algorithms named after wolves, whales, hawks or eagles help to run the right tests "
        "first? On 346 real Java faults, under equal budgets, they found faults no earlier than a random "
        "shuffle, although some reached far higher coverage scores. Simple greedy prioritization did "
        "better on average and was many times faster. On real continuous-integration builds, none beat running the most "
        "recently failed tests first. New prioritization algorithms should be compared with such simple "
        "baselines.")
(out / "graphical_toc.txt").write_text(text + "\n", encoding="utf-8")
print("words:", len(text.split()))
print(m.round(4))
