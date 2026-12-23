"""Inspect the structure of one Defects4J+M TestCoverage.h5 file."""
import sys
import h5py
import numpy as np

path = sys.argv[1]
with h5py.File(path, "r") as f:
    def show(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"{name}: shape={obj.shape} dtype={obj.dtype}")
    f.visititems(show)
    for key in f.keys():
        ds = f[key]
        if isinstance(ds, h5py.Dataset):
            sample = ds[: min(5, ds.shape[0])] if ds.shape else ds[()]
            print(f"  {key} sample: {sample}")
    row = f["row"][:]
    col = f["column"][:]
    data = f["data"][:]
    tests = f["columnTestNamesArray"][:]
    methods = f["rowMethodNamesArray"][:]
    print("n_tests (column names):", len(tests), "| n_methods (row names):", len(methods))
    print("row max:", row.max(), "col max:", col.max(), "nnz:", len(data))
    print("data unique (first 10):", np.unique(data)[:10])
