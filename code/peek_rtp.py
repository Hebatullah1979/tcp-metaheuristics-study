"""Print the first lines of selected RTPTorrent CSVs straight from the zip.

Usage: python -I peek_rtp.py <rtp-torrent-v11.zip> <project_dir_name>
"""
import io
import sys
import zipfile

zpath, proj = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(zpath) as z:
    names = [n for n in z.namelist() if n.startswith(f"rtp-torrent/{proj}/")]
    for n in names:
        print("FILE", n)
    for n in names:
        if n.endswith(".csv") and not n.endswith("-patches.csv"):
            print(f"\n===== {n} =====")
            with z.open(n) as fh:
                for i, line in enumerate(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
                    print(line.rstrip()[:300])
                    if i >= 6:
                        break
