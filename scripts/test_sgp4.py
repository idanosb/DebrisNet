"""Small sgp4 sanity check before building the graph.

1. Takes one debris piece from each group and computes its position and
   velocity at the simulation start time.
2. Checks that the altitude sgp4 gives matches the altitude expected from
   the orbit's MEAN_MOTION and ECCENTRICITY (between perigee and apogee).
3. Runs sgp4 on all pieces at that time and counts how many fail.

Usage: python scripts/test_sgp4.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, jday

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "debris_all.csv"

EARTH_RADIUS = 6378.137   # km
MU = 398600.4418          # km^3/s^2, Earth's gravitational parameter

# Simulation start: the day after the data was downloaded (2026-11-20).
START = (2026, 11, 21, 0, 0, 0)

# Read every field as text, the way sgp4's OMM parser expects it.
df = pd.read_csv(DATA, dtype=str)


def make_satrec(row):
    sat = Satrec()
    omm.initialize(sat, row.to_dict())
    return sat


def expected_altitudes(row):
    """Perigee and apogee altitude (km) from mean motion and eccentricity."""
    n = float(row["MEAN_MOTION"]) * 2 * np.pi / 86400   # rev/day -> rad/s
    a = (MU / n**2) ** (1 / 3)                          # semi-major axis, km
    e = float(row["ECCENTRICITY"])
    return a * (1 - e) - EARTH_RADIUS, a * (1 + e) - EARTH_RADIUS


jd, fr = jday(*START)
print(f"Time: {START[0]}-{START[1]:02d}-{START[2]:02d} {START[3]:02d}:{START[4]:02d}:{START[5]:02d} UTC\n")

# --- 1 + 2: one piece per group -------------------------------------------
for group in ["fengyun", "cosmos", "iridium"]:
    row = df[df["group"] == group].iloc[0]
    sat = make_satrec(row)
    err, r, v = sat.sgp4(jd, fr)
    r, v = np.array(r), np.array(v)
    alt = np.linalg.norm(r) - EARTH_RADIUS
    speed = np.linalg.norm(v)
    peri, apo = expected_altitudes(row)
    # Margin: sgp4 adds short-period effects of Earth's bulge on top of the
    # plain ellipse, which move the position by a few to ~20 km.
    ok = peri - 20 <= alt <= apo + 20
    print(f"{group:8s} {row['OBJECT_NAME']} (NORAD {row['NORAD_CAT_ID']}, epoch {row['EPOCH'][:16]})")
    print(f"  error code : {err}")
    print(f"  position   : x={r[0]:9.1f}  y={r[1]:9.1f}  z={r[2]:9.1f} km")
    print(f"  velocity   : {speed:.2f} km/s")
    print(f"  altitude   : {alt:.0f} km  (expected between {peri:.0f} and {apo:.0f}) -> {'OK' if ok else 'CHECK'}\n")

# --- 3: all pieces at once ------------------------------------------------
sats = [make_satrec(row) for _, row in df.iterrows()]
arr = SatrecArray(sats)
e, r, v = arr.sgp4(np.array([jd]), np.array([fr]))   # shapes (n, 1), (n, 1, 3)
e, r = e[:, 0], r[:, 0]
good = e == 0
alt = np.linalg.norm(r[good], axis=1) - EARTH_RADIUS

print(f"All pieces: {len(sats)}, sgp4 succeeded for {good.sum()}, failed for {(~good).sum()}")
if (~good).any():
    print(df.loc[~good, ["OBJECT_NAME", "NORAD_CAT_ID", "group"]].assign(error=e[~good]).to_string())
print(f"Altitude range: {alt.min():.0f} - {alt.max():.0f} km, median {np.median(alt):.0f} km")
