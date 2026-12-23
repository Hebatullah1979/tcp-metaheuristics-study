"""Convert Defects4J+M coverage (HDF5 inside zip) into compact .npz files.

Usage: python -I preprocess_d4jm.py <extracted_d4jm_root> <out_dir>

For each bug it stores:
  cov_indptr, cov_indices : CSR test x method boolean coverage (test rows)
  tests                   : test names (str)
  failing                 : indices of failing (fault-revealing) tests
and writes a summary CSV with sizes and the failing-test match rate.
"""
import csv
import io
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

PROJECTS = ["Chart", "Closure", "Lang", "Math", "Time"]


def load_bug(bug_dir: Path):
    with zipfile.ZipFile(bug_dir / "TestCoverage.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".h5")][0]
        buf = io.BytesIO(z.read(name))
    with h5py.File(buf, "r") as f:
        # Note: in this dataset 'row' indexes tests and 'column' indexes methods.
        r = f["row"][:]
        c = f["column"][:]
        frac = f["data"][:].astype(float)
        tests = [t.decode() for t in f["columnTestNamesArray"][:]]
        n_methods = len(f["rowMethodNamesArray"])
    keep = frac > 0
    m = sp.csr_matrix(
        (np.ones(keep.sum(), dtype=bool), (r[keep], c[keep])),
        shape=(len(tests), n_methods),
    )
    m.sum_duplicates()
    failing_names = [
        ln.strip() for ln in (bug_dir / "FailedTests.txt").read_text().splitlines() if ln.strip()
    ]
    idx = {t: i for i, t in enumerate(tests)}
    failing = np.array([idx[t] for t in failing_names if t in idx], dtype=np.int64)
    return m, tests, failing, len(failing_names)


def main(root: str, out: str):
    root_p = Path(root)
    base = next(p for p in root_p.iterdir() if p.is_dir())
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    rows = []
    for proj in PROJECTS:
        bugs = sorted((base / proj).iterdir(), key=lambda p: int(p.name))
        for b in bugs:
            try:
                m, tests, failing, n_fail_listed = load_bug(b)
            except (zipfile.BadZipFile, OSError, IndexError, KeyError) as e:
                print(f"{proj}-{b.name}: SKIPPED ({type(e).__name__}: {e})", flush=True)
                rows.append([proj, b.name, 0, 0, 0, 0, 0, 0, f"skipped: {type(e).__name__}"])
                continue
            np.savez_compressed(
                out_p / f"{proj}_{b.name}.npz",
                cov_indptr=m.indptr, cov_indices=m.indices, shape=np.array(m.shape),
                tests=np.array(tests), failing=failing,
            )
            covered = int((np.diff(m.indptr) > 0).sum())
            status = "ok" if len(failing) else "no_failing_test_matched"
            rows.append([proj, b.name, m.shape[0], covered, m.shape[1], m.nnz,
                         n_fail_listed, len(failing), status])
            print(f"{proj}-{b.name}: tests={m.shape[0]} covering={covered} "
                  f"methods={m.shape[1]} failing={len(failing)}/{n_fail_listed}", flush=True)
    with open(out_p / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["project", "bug", "n_tests", "n_tests_covering", "n_methods", "nnz",
                    "failing_listed", "failing_matched", "status"])
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
