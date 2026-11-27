"""Merge the three CelesTrak debris files into one table.

Each input file holds the debris of one breakup event. The merged file keeps
every column, adds a "group" column naming the event the piece came from, and
drops the three parent satellites so that only debris remains.

Usage: python scripts/merge_data.py
Output: data/debris_all.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GP_DIR = ROOT / "data" / "gp"
OUT = ROOT / "data" / "debris_all.csv"

# file name -> group label
FILES = {
    "fengyun-1c-debris.csv": "fengyun",
    "cosmos-2251-debris.csv": "cosmos",
    "iridium-33-debris.csv": "iridium",
}

frames = []
for name, group in FILES.items():
    df = pd.read_csv(GP_DIR / name)
    df["group"] = group
    frames.append(df)
    print(f"{name}: {len(df)} objects")

merged = pd.concat(frames, ignore_index=True)

# Each file also lists the satellite that broke up. It is not debris,
# so it is not a node in the graph.
PARENTS = {
    25730: "FENGYUN 1C",
    22675: "COSMOS 2251",
    24946: "IRIDIUM 33",
}
is_parent = merged["NORAD_CAT_ID"].isin(PARENTS)
if is_parent.sum() != len(PARENTS):
    raise SystemExit(f"Expected {len(PARENTS)} parent satellites, found {is_parent.sum()}")
merged = merged[~is_parent].reset_index(drop=True)
print(f"Removed {len(PARENTS)} parent satellites: {', '.join(PARENTS.values())}")

# NORAD_CAT_ID is the node id in the graph, so it must be unique.
dups = merged[merged["NORAD_CAT_ID"].duplicated(keep=False)]
if not dups.empty:
    raise SystemExit(f"Duplicate NORAD_CAT_ID values:\n{dups[['NORAD_CAT_ID', 'OBJECT_NAME', 'group']]}")

merged.to_csv(OUT, index=False)
print(f"Total: {len(merged)} objects -> {OUT.relative_to(ROOT)}")
print(merged["group"].value_counts().to_string())
