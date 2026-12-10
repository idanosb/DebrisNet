"""Find debris close approaches with sgp4 and save them as graph edges.

Edge rule: two debris pieces get an edge if, at any moment during the
7-day window, the distance between them is THRESHOLD_KM or less.

How it works, for every time step (every STEP_S seconds):
  1. sgp4 gives each piece's position and velocity.
  2. A KD-tree finds the pairs that are roughly close (within R_COARSE).
  3. For those pairs only, the exact closest approach inside the step is
     computed from positions and velocities (straight-line motion over a
     few seconds), so encounters that happen *between* steps are not missed.
  4. Pairs whose closest approach is <= THRESHOLD_KM are recorded.

The positions are never stored: they are computed in chunks and discarded,
so memory stays small. Only the edges are saved.

Usage: python scripts/find_edges.py
       python scripts/find_edges.py --data <folder> --start YYYY-MM-DD
         (another data folder, e.g. a snapshot; the window starts at 00:00 UTC
          on that date, normally the day after the download)
Input:  data/debris_all.csv   (from merge_data.py)
Output: data/edges.csv        one row per edge:
        norad_a, norad_b, min_dist_km, tca_utc, rel_speed_km_s
"""
import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, jday

# Paths are built from this file's location, so the script runs from any folder.
ROOT = Path(__file__).resolve().parent.parent

# --data picks another data folder (for example data/snapshots/2026-12-10) and
# --start the first day of its window; without them: data/ and 2026-11-21.
parser = argparse.ArgumentParser(description="Find close approaches between debris pieces.")
parser.add_argument("--data", default=ROOT / "data", type=Path,
                    help="data folder with debris_all.csv (default: data/)")
parser.add_argument("--start", default="2026-11-21",
                    help="window start date, YYYY-MM-DD, at 00:00 UTC (default: 2026-11-21)")
args = parser.parse_args()
DATA_DIR = args.data.resolve()
DATA = DATA_DIR / "debris_all.csv"
OUT = DATA_DIR / "edges.csv"

# --- parameters --------------------------------------------------------------
THRESHOLD_KM = 5.0                     # edge threshold (same as CelesTrak SOCRATES)
DAYS = 7                               # simulation window (same as SOCRATES)
STEP_S = 10.0                          # seconds between position computations
START = datetime.strptime(args.start, "%Y-%m-%d")  # UTC, day after the data download

# Coarse search radius for the KD-tree.
# Two pieces can approach each other at up to ~16 km/s (head-on in low orbit:
# each moves at ~7.5-8 km/s, in opposite directions).
# Each step covers +-STEP_S/2 seconds, so a pair that comes within the
# threshold during that interval is at most this far apart at the step itself:
#   threshold + (max closing speed) * (half a step) = 5 + 16 * 5 = 85 km.
# Any pair farther apart than that cannot reach 5 km within this step, so
# skipping it never loses an edge. It only saves time.
V_REL_MAX = 16.0                       # km/s
R_COARSE = THRESHOLD_KM + V_REL_MAX * STEP_S / 2   # = 85 km

# sgp4 is called for 360 steps (1 hour) at a time. Calling it once for the
# whole week would need ~8 GB of memory for the positions; calling it once per
# step would be slow. One hour is a middle ground (~45 MB per chunk).
CHUNK = 360                            # steps computed by sgp4 at once (1 hour)

# --- load debris -------------------------------------------------------------
# Read every field as text, the way sgp4's OMM parser expects it, and turn
# each row into an sgp4 satellite object (Satrec).
df = pd.read_csv(DATA, dtype=str)      # text, as sgp4's OMM parser expects
sats = []
for _, row in df.iterrows():
    sat = Satrec()
    omm.initialize(sat, row.to_dict())
    sats.append(sat)
# SatrecArray: all satellites in one object, so sgp4 computes them all in a
# single fast call instead of a Python loop over 2,680 objects.
arr = SatrecArray(sats)
# Inside the simulation, pieces are referred to by their row number (0..2679).
# This array maps a row number back to the piece's NORAD_CAT_ID.
norad = df["NORAD_CAT_ID"].astype(int).to_numpy()
print(f"Loaded {len(sats)} debris pieces")

n_steps = int(DAYS * 86400 / STEP_S)   # 7 days * 86,400 s / 10 s = 60,480 steps
# sgp4 takes time as a Julian date split into whole days (jd0) and a fraction
# of a day (fr0); splitting keeps full precision down to milliseconds.
jd0, fr0 = jday(START.year, START.month, START.day, START.hour, START.minute, START.second)
print(f"Window: {START:%Y-%m-%d %H:%M} UTC + {DAYS} days, {n_steps} steps of {STEP_S:.0f} s, "
      f"coarse radius {R_COARSE:.0f} km, threshold {THRESHOLD_KM} km")

# --- simulate ----------------------------------------------------------------
# Every hit is appended here; duplicates of the same pair are merged at the end.
# Each list collects one numpy array per time step that had hits:
#   hit_a, hit_b: row numbers of the two pieces
#   hit_d:        closest distance (km)
#   hit_t:        time of closest approach (seconds from START)
#   hit_v:        relative speed (km/s)
hit_a, hit_b, hit_d, hit_t, hit_v = [], [], [], [], []
failed = np.zeros(len(sats), dtype=bool)  # pieces sgp4 could not compute at some step

t_start = time.time()
# Outer loop: one chunk (1 hour of steps) at a time.
for c0 in range(0, n_steps, CHUNK):
    steps = np.arange(c0, min(c0 + CHUNK, n_steps))   # step numbers in this chunk
    # Time of each step as a fraction of a day added to the start time
    # (a step of 10 s = 10 / 86,400 of a day). fr may grow past 1; sgp4 just
    # adds jd + fr, so that is fine.
    fr = fr0 + steps * STEP_S / 86400.0
    jd = np.full_like(fr, jd0)        # same whole-day part for every step
    # err: error code per piece per step (0 = OK)
    # r, v: position (km) and velocity (km/s) per piece per step
    err, r, v = arr.sgp4(jd, fr)       # shapes (n_sats, n_t), (n_sats, n_t, 3)
    # Remember any piece that failed at least once in this chunk
    # (|= is "or-equals": once True, it stays True).
    failed |= (err != 0).any(axis=1)

    # Inner loop: one time step at a time.
    for k, step in enumerate(steps):
        # Row numbers of the pieces sgp4 computed successfully at this step.
        # A piece that decayed into the atmosphere returns an error from then
        # on and is simply left out.
        ok = np.nonzero(err[:, k] == 0)[0]   # skip pieces sgp4 failed on
        R, V = r[ok, k], v[ok, k]            # positions and velocities at this step

        # Coarse filter: all pairs of pieces currently within R_COARSE km.
        # A KD-tree splits space into boxes, so it finds close pairs without
        # comparing all ~3.6 million pairs. Each row of `pairs` is (a, b) with
        # a < b, where a and b are positions in R (not yet row numbers).
        pairs = cKDTree(R).query_pairs(R_COARSE, output_type="ndarray")
        if len(pairs) == 0:
            continue
        a, b = pairs[:, 0], pairs[:, 1]

        # Exact closest approach for each candidate pair.
        # Over a few seconds both pieces move in nearly straight lines, so the
        # vector from a to b at time t (seconds from this step) is
        #   dr(t) = dr + dv * t
        # where dr is the separation now and dv is the relative velocity.
        # Relative motion: dr(t) = dr + dv * t, t in seconds from this step.
        dr = R[b] - R[a]
        dv = V[b] - V[a]
        # np.einsum("ij,ij->i", x, y) is the dot product of each row of x with
        # the matching row of y (one number per pair), done for all pairs at once.
        dv2 = np.einsum("ij,ij->i", dv, dv)   # |dv|^2, squared relative speed
        # The distance |dr + dv*t| is smallest when its derivative is zero:
        #   d/dt |dr + dv*t|^2 = 2 dv.(dr + dv*t) = 0  ->  t = -(dr.dv) / |dv|^2
        # np.maximum(..., 1e-12) avoids dividing by zero if dv is ~0.
        t_ca = -np.einsum("ij,ij->i", dr, dv) / np.maximum(dv2, 1e-12)
        # This step is only responsible for the interval [-5 s, +5 s] around it;
        # the neighboring steps cover the rest. If the true minimum is outside
        # that interval, the closest point *inside* it is at the edge.
        t_ca = np.clip(t_ca, -STEP_S / 2, STEP_S / 2)   # stay inside this step
        # Distance at that moment. t_ca[:, None] turns the 1-D array into a
        # column so it multiplies each (x, y, z) row of dv.
        d_min = np.linalg.norm(dr + dv * t_ca[:, None], axis=1)

        # Keep only the pairs that really came within the threshold.
        close = d_min <= THRESHOLD_KM
        if close.any():
            # ok[...] converts positions in R back to row numbers in the table.
            hit_a.append(ok[a[close]])
            hit_b.append(ok[b[close]])
            hit_d.append(d_min[close])
            hit_t.append(step * STEP_S + t_ca[close])   # seconds from START
            hit_v.append(np.sqrt(dv2[close]))           # relative speed, km/s

    # Progress message once per simulated day (every 24 chunks of 1 hour).
    done_days = (steps[-1] + 1) * STEP_S / 86400
    if done_days == int(done_days):
        print(f"  day {int(done_days)} done, {time.time() - t_start:.0f} s")

print(f"Simulation finished in {time.time() - t_start:.0f} s")
if failed.any():
    print(f"sgp4 failed at some step for {failed.sum()} pieces "
          f"(skipped at those steps): {', '.join(map(str, norad[failed]))}")

# --- one row per pair: keep the closest of its encounters --------------------
# A pair may be recorded many times: once per encounter during the week, and
# sometimes in two neighboring steps for the same encounter. The graph needs
# one edge per pair, so only the closest encounter is kept.
hits = pd.DataFrame({
    "i": np.concatenate(hit_a), "j": np.concatenate(hit_b),
    "min_dist_km": np.concatenate(hit_d),
    "t_s": np.concatenate(hit_t),
    "rel_speed_km_s": np.concatenate(hit_v),
})
# KD-tree pairs are always ordered i < j, so (i, j) identifies the pair.
# (The order survives the ok[...] conversion, because ok is sorted.)
# groupby(...)["min_dist_km"].idxmin() gives, for each pair, the row with the
# smallest distance; .loc[...] then keeps exactly those rows.
edges = hits.loc[hits.groupby(["i", "j"])["min_dist_km"].idxmin()].reset_index(drop=True)

# Replace row numbers with NORAD ids, and seconds-from-start with a readable
# UTC time of closest approach (TCA).
edges["norad_a"] = norad[edges["i"]]
edges["norad_b"] = norad[edges["j"]]
edges["tca_utc"] = [(START + timedelta(seconds=float(s))).strftime("%Y-%m-%dT%H:%M:%S")
                    for s in edges["t_s"]]
edges = edges[["norad_a", "norad_b", "min_dist_km", "tca_utc", "rel_speed_km_s"]]
edges = edges.round({"min_dist_km": 3, "rel_speed_km_s": 3})   # meter / m/s precision
edges.to_csv(OUT, index=False)

# --- summary -----------------------------------------------------------------
group = dict(zip(norad, df["group"]))   # NORAD id -> group label
# An edge is "cross" if its two pieces come from different breakup events.
cross = sum(group[x] != group[y] for x, y in zip(edges["norad_a"], edges["norad_b"]))
# | is set union: every piece that appears on either side of some edge.
nodes_with_edges = len(set(edges["norad_a"]) | set(edges["norad_b"]))
print(f"\nEdges: {len(edges)}  ->  {OUT.relative_to(ROOT)}")
print(f"Pieces with at least one edge: {nodes_with_edges} of {len(sats)}")
print(f"Edges between different groups: {cross}")
print(f"Min distance: median {edges['min_dist_km'].median():.2f} km, "
      f"relative speed: median {edges['rel_speed_km_s'].median():.1f} km/s")
