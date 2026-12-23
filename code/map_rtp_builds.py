"""Map Travis jobs to builds for RTPTorrent.

Usage: python -I map_rtp_builds.py <rtp-torrent-v11.zip> <processed_rtp_dir>

Jobs built from the same set of commits (tr_all_built_commits.csv) are treated as
one build. Re-runs of the same commits are merged too, which is conservative.
Writes <processed_rtp_dir>/job_builds.npz with arrays job and build.
"""
import glob
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

zpath, rtp = sys.argv[1], Path(sys.argv[2])
jobs = np.unique(np.concatenate([pd.read_csv(f, usecols=["job"]).job.unique()
                                 for f in sorted(glob.glob(str(rtp / "*.csv.gz")))]))
with zipfile.ZipFile(zpath) as z, z.open("rtp-torrent/tr_all_built_commits.csv") as fh:
    c = pd.read_csv(fh)
c = c[c.tr_job_id.isin(jobs)].drop_duplicates().sort_values(["tr_job_id", "git_commit_id"])
sig = c.groupby("tr_job_id").git_commit_id.agg("|".join)
np.savez_compressed(rtp / "job_builds.npz", job=sig.index.to_numpy("int64"),
                    build=pd.factorize(sig)[0].astype("int64"))
print(f"jobs={len(jobs)} mapped={len(sig)} builds={sig.nunique()}")
