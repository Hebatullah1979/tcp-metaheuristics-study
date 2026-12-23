"""Reduce RTPTorrent per-project CSVs (streamed from the zip) to compact files.

Usage: python -I preprocess_rtp.py <rtp-torrent-v11.zip> <out_dir>

For every project it writes <out_dir>/<project>.csv.gz with columns
  job (int), test (int id), duration (float s), failed (0/1)
ordered by Travis job id (a monotone proxy for time), plus <project>_tests.txt
(test-class names, index = id), and a summary.csv over projects.
A test class is "failed" in a job if failures + errors > 0.
"""
import csv
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

zpath, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = []
with zipfile.ZipFile(zpath) as z:
    projects = sorted({n.split("/")[1] for n in z.namelist()
                       if n.count("/") >= 2 and n.split("/")[1]})
    for proj in projects:
        main = f"rtp-torrent/{proj}/{proj}.csv"
        if main not in z.namelist():
            continue
        name_to_id: dict[str, int] = {}
        parts = []
        with z.open(main) as fh:
            for chunk in pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"),
                                     usecols=["travisJobId", "testName", "duration",
                                              "failures", "errors"],
                                     chunksize=500_000):
                ids = []
                for t in chunk["testName"].astype(str):
                    i = name_to_id.get(t)
                    if i is None:
                        i = name_to_id[t] = len(name_to_id)
                    ids.append(i)
                parts.append(pd.DataFrame({
                    "job": chunk["travisJobId"].astype("int64"),
                    "test": ids,
                    "duration": chunk["duration"].astype(float).clip(lower=0),
                    "failed": ((chunk["failures"] + chunk["errors"]) > 0).astype("int8"),
                }))
        df = pd.concat(parts, ignore_index=True)
        # A test class can appear more than once per job (e.g. retries): aggregate.
        df = (df.groupby(["job", "test"], sort=False)
                .agg(duration=("duration", "sum"), failed=("failed", "max"))
                .reset_index().sort_values(["job", "test"]))
        df.to_csv(out / f"{proj}.csv.gz", index=False, compression="gzip")
        names = [None] * len(name_to_id)
        for n, i in name_to_id.items():
            names[i] = n
        (out / f"{proj}_tests.txt").write_text("\n".join(names), encoding="utf-8")
        per_job = df.groupby("job").agg(n=("test", "size"), fail=("failed", "sum"))
        rows.append([proj, len(per_job), int((per_job.fail > 0).sum()),
                     round(per_job.n.mean(), 1), int(per_job.n.max()), len(names)])
        print(f"{proj}: jobs={len(per_job)} failing_jobs={(per_job.fail > 0).sum()} "
              f"mean_tests={per_job.n.mean():.1f} max_tests={per_job.n.max()}", flush=True)

with open(out / "summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["project", "jobs", "failing_jobs", "mean_tests_per_job",
                "max_tests_per_job", "distinct_tests"])
    w.writerows(rows)
