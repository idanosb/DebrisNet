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
Input:  data/debris_all.csv   (from merge_data.py)
Output: data/edges.csv        one row per edge:
        norad_a, norad_b, min_dist_km, tca_utc, rel_speed_km_s
"""
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, jday

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "debris_all.csv"
OUT = ROOT / "data" / "edges.csv"

# --- parameters --------------------------------------------------------------
THRESHOLD_KM = 5.0                     # edge threshold (same as CelesTrak SOCRATES)
DAYS = 7                               # simulation window (same as SOCRATES)
STEP_S = 10.0                          # seconds between position computations
START = datetime(2026, 11, 21, 0, 0, 0)  # UTC, day after the data download

# Two pieces can approach each other at up to ~16 km/s (head-on in low orbit).
# Each step covers +-STEP_S/2 seconds, so a pair that comes within the
# threshold during that interval is at most this far apart at the step itself:
V_REL_MAX = 16.0                       # km/s
R_COARSE = THRESHOLD_KM + V_REL_MAX * STEP_S / 2   # = 85 km

CHUNK = 360                            # steps computed by sgp4 at once (1 hour)

# --- load debris -------------------------------------------------------------
df = pd.read_csv(DATA, dtype=str)      # text, as sgp4's OMM parser expects
sats = []
for _, row in df.iterrows():
    sat = Satrec()
    omm.initialize(sat, row.to_dict())
    sats.append(sat)
arr = SatrecArray(sats)
norad = df["NORAD_CAT_ID"].astype(int).to_numpy()
print(f"Loaded {len(sats)} debris pieces")

n_steps = int(DAYS * 86400 / STEP_S)
jd0, fr0 = jday(START.year, START.month, START.day, START.hour, START.minute, START.second)
print(f"Window: {START:%Y-%m-%d %H:%M} UTC + {DAYS} days, {n_steps} steps of {STEP_S:.0f} s, "
      f"coarse radius {R_COARSE:.0f} km, threshold {THRESHOLD_KM} km")

# --- simulate ----------------------------------------------------------------
# Every hit is appended here; duplicates of the same pair are merged at the end.
hit_a, hit_b, hit_d, hit_t, hit_v = [], [], [], [], []
failed = np.zeros(len(sats), dtype=bool)  # pieces sgp4 could not compute at some step

t_start = time.time()
for c0 in range(0, n_steps, CHUNK):
    steps = np.arange(c0, min(c0 + CHUNK, n_steps))
    fr = fr0 + steps * STEP_S / 86400.0
    jd = np.full_like(fr, jd0)
    err, r, v = arr.sgp4(jd, fr)       # shapes (n_sats, n_t), (n_sats, n_t, 3)
    failed |= (err != 0).any(axis=1)

    for k, step in enumerate(steps):
        ok = np.nonzero(err[:, k] == 0)[0]   # skip pieces sgp4 failed on
        R, V = r[ok, k], v[ok, k]

        pairs = cKDTree(R).query_pairs(R_COARSE, output_type="ndarray")
        if len(pairs) == 0:
            continue
        a, b = pairs[:, 0], pairs[:, 1]

        # Relative motion: dr(t) = dr + dv * t, t in seconds from this step.
        dr = R[b] - R[a]
        dv = V[b] - V[a]
        dv2 = np.einsum("ij,ij->i", dv, dv)
        t_ca = -np.einsum("ij,ij->i", dr, dv) / np.maximum(dv2, 1e-12)
        t_ca = np.clip(t_ca, -STEP_S / 2, STEP_S / 2)   # stay inside this step
        d_min = np.linalg.norm(dr + dv * t_ca[:, None], axis=1)

        close = d_min <= THRESHOLD_KM
        if close.any():
            hit_a.append(ok[a[close]])
            hit_b.append(ok[b[close]])
            hit_d.append(d_min[close])
            hit_t.append(step * STEP_S + t_ca[close])   # seconds from START
            hit_v.append(np.sqrt(dv2[close]))

    done_days = (steps[-1] + 1) * STEP_S / 86400
    if done_days == int(done_days):
        print(f"  day {int(done_days)} done, {time.time() - t_start:.0f} s")

print(f"Simulation finished in {time.time() - t_start:.0f} s")
if failed.any():
    print(f"sgp4 failed at some step for {failed.sum()} pieces "
          f"(skipped at those steps): {', '.join(map(str, norad[failed]))}")

# --- one row per pair: keep the closest of its encounters --------------------
hits = pd.DataFrame({
    "i": np.concatenate(hit_a), "j": np.concatenate(hit_b),
    "min_dist_km": np.concatenate(hit_d),
    "t_s": np.concatenate(hit_t),
    "rel_speed_km_s": np.concatenate(hit_v),
})
# KD-tree pairs are always ordered i < j, so (i, j) identifies the pair.
edges = hits.loc[hits.groupby(["i", "j"])["min_dist_km"].idxmin()].reset_index(drop=True)

edges["norad_a"] = norad[edges["i"]]
edges["norad_b"] = norad[edges["j"]]
edges["tca_utc"] = [(START + timedelta(seconds=float(s))).strftime("%Y-%m-%dT%H:%M:%S")
                    for s in edges["t_s"]]
edges = edges[["norad_a", "norad_b", "min_dist_km", "tca_utc", "rel_speed_km_s"]]
edges = edges.round({"min_dist_km": 3, "rel_speed_km_s": 3})
edges.to_csv(OUT, index=False)

# --- summary -----------------------------------------------------------------
group = dict(zip(norad, df["group"]))
cross = sum(group[x] != group[y] for x, y in zip(edges["norad_a"], edges["norad_b"]))
nodes_with_edges = len(set(edges["norad_a"]) | set(edges["norad_b"]))
print(f"\nEdges: {len(edges)}  ->  {OUT.relative_to(ROOT)}")
print(f"Pieces with at least one edge: {nodes_with_edges} of {len(sats)}")
print(f"Edges between different groups: {cross}")
print(f"Min distance: median {edges['min_dist_km'].median():.2f} km, "
      f"relative speed: median {edges['rel_speed_km_s'].median():.1f} km/s")
