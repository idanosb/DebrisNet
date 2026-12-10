"""Merge the three CelesTrak debris files into one table.

Each input file holds the debris of one breakup event. The merged file keeps
every column, adds a "group" column naming the event the piece came from, and
drops the three parent satellites so that only debris remains.

Usage: python scripts/merge_data.py                  (reads data/gp/)
       python scripts/merge_data.py --data <folder>  (reads <folder>/gp/, e.g. a snapshot)
Output: debris_all.csv in the same data folder
"""
import argparse
from pathlib import Path

import pandas as pd

# --- paths ---------------------------------------------------------------------
# Paths are built from this file's location, not from the current directory,
# so the script works no matter which folder it is run from.
# __file__ = scripts/merge_data.py -> .parent = scripts/ -> .parent = project root
ROOT = Path(__file__).resolve().parent.parent

# --data picks another data folder (for example data/snapshots/2026-12-10);
# without it the script uses data/, as before.
parser = argparse.ArgumentParser(description="Merge the three CelesTrak debris files.")
parser.add_argument("--data", default=ROOT / "data", type=Path,
                    help="data folder with the downloads in gp/ (default: data/)")
DATA_DIR = parser.parse_args().data.resolve()
GP_DIR = DATA_DIR / "gp"
OUT = DATA_DIR / "debris_all.csv"

# Input files and the label each one gets in the "group" column.
# The label is the breakup event the debris came from; later it is the
# "ground truth" that the graph's communities are compared against.
FILES = {
    "fengyun-1c-debris.csv": "fengyun",
    "cosmos-2251-debris.csv": "cosmos",
    "iridium-33-debris.csv": "iridium",
}

# --- step 1: read each file and tag its rows with the group ----------------------
frames = []
for name, group in FILES.items():
    df = pd.read_csv(GP_DIR / name)
    df["group"] = group          # same value for every row of this file
    frames.append(df)
    print(f"{name}: {len(df)} objects")

# Stack the three tables on top of each other. All three files have the same
# columns, so this is a simple concatenation. ignore_index=True renumbers the
# rows 0..N-1 instead of keeping each file's own 0, 1, 2, ... numbering.
merged = pd.concat(frames, ignore_index=True)

# --- step 2: remove the parent satellites ----------------------------------------
# Each file also lists the satellite that broke up. It is not debris,
# so it is not a node in the graph.
# They are matched by NORAD_CAT_ID rather than by name, because names are not
# guaranteed to be unique or consistent; the catalog number is.
PARENTS = {
    25730: "FENGYUN 1C",
    22675: "COSMOS 2251",
    24946: "IRIDIUM 33",
}
is_parent = merged["NORAD_CAT_ID"].isin(PARENTS)   # True/False for each row
# Safety check: if the data is ever re-downloaded and a parent is missing (or
# appears twice), stop instead of silently producing a different node set.
if is_parent.sum() != len(PARENTS):
    raise SystemExit(f"Expected {len(PARENTS)} parent satellites, found {is_parent.sum()}")
# ~ means "not": keep every row that is not a parent.
merged = merged[~is_parent].reset_index(drop=True)
print(f"Removed {len(PARENTS)} parent satellites: {', '.join(PARENTS.values())}")

# --- step 3: check that every piece has a unique id ------------------------------
# NORAD_CAT_ID is the node id in the graph, so it must be unique.
# keep=False marks *all* copies of a duplicated id, so the error shows every one.
dups = merged[merged["NORAD_CAT_ID"].duplicated(keep=False)]
if not dups.empty:
    raise SystemExit(f"Duplicate NORAD_CAT_ID values:\n{dups[['NORAD_CAT_ID', 'OBJECT_NAME', 'group']]}")

# --- step 4: save ----------------------------------------------------------------
# index=False: don't write pandas' row numbers as an extra column.
merged.to_csv(OUT, index=False)
print(f"Total: {len(merged)} objects -> {OUT.relative_to(ROOT)}")
print(merged["group"].value_counts().to_string())
