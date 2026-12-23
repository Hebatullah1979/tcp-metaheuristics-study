"""POST HOC (written on 7 Dec 2026 AFTER the rerun results were seen; descriptive only).

The per-project table suggested that the advantage of additional greedy over the search
algorithms comes from Closure. This script reports the APFD difference (additional greedy
minus each technique) with a bootstrap CI separately for Closure and for the other four
projects. No tests; not part of the planned analysis.

Usage: python -I posthoc_closure.py <rerun_dir> <full_dir> <out_md>
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
RERUN, FULL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.argv = ["analyze.py", str(RERUN), str(RERUN)]
import analyze as A  # noqa: E402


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
base = full[full.technique.isin(["Random", "TotalGreedy", "AdditionalGreedy"])]
rer = load(RERUN)
df = pd.concat([base, rer])
mat = df.groupby(["bug", "technique"]).apfd.mean().unstack()
proj = mat.index.str.split("_").str[0]
lines = ["# POST HOC: additional greedy minus technique, APFD, by project group", ""]
for name, mask in (("Closure", proj == "Closure"), ("other four projects", proj != "Closure")):
    sub = mat[mask]
    lines.append(f"## {name} (n={len(sub)})")
    for t in [c for c in sub.columns if c != "AdditionalGreedy"]:
        m, lo, hi = A.boot_ci(sub["AdditionalGreedy"] - sub[t])
        lines.append(f"- AG - {t}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    lines.append("")
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
