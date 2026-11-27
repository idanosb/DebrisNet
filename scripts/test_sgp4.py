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

# Paths are built from this file's location, so the script runs from any folder.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "debris_all.csv"

# Physical constants (WGS-84 values, the same Earth model sgp4 uses).
EARTH_RADIUS = 6378.137   # km, radius at the equator
MU = 398600.4418          # km^3/s^2, Earth's gravitational parameter (G * Earth mass)

# Simulation start: the day after the data was downloaded (2026-11-20).
# Format: (year, month, day, hour, minute, second), in UTC.
START = (2026, 11, 21, 0, 0, 0)

# Read every field as text, the way sgp4's OMM parser expects it.
# (If pandas read the numbers as floats first, it could change their written
# form, e.g. ".0001" -> "0.0001". Keeping the original text avoids any doubt.)
df = pd.read_csv(DATA, dtype=str)


def make_satrec(row):
    """Turn one row of the table into an sgp4 satellite object (Satrec).

    A Satrec holds the orbital elements of one object in the form sgp4 needs.
    omm.initialize reads the OMM/GP columns (EPOCH, MEAN_MOTION, ECCENTRICITY,
    INCLINATION, RA_OF_ASC_NODE, ARG_OF_PERICENTER, MEAN_ANOMALY, BSTAR, ...)
    from a dict of column name -> text value, and fills the Satrec with them.
    After that, sat.sgp4(time) returns the object's position and velocity.
    """
    sat = Satrec()
    omm.initialize(sat, row.to_dict())
    return sat


def expected_altitudes(row):
    """Perigee and apogee altitude (km) from mean motion and eccentricity.

    This is an independent check that does not use sgp4: it treats the orbit
    as a plain ellipse (Kepler) and returns the lowest and highest altitude on
    it. If sgp4's altitude falls between the two, sgp4 is reading the data
    correctly.
    """
    # MEAN_MOTION is in revolutions per day; Kepler's law needs radians per
    # second. One revolution = 2*pi radians, one day = 86,400 seconds.
    n = float(row["MEAN_MOTION"]) * 2 * np.pi / 86400   # rev/day -> rad/s
    # Kepler's third law: n^2 * a^3 = MU  ->  a = (MU / n^2)^(1/3).
    # a (semi-major axis) is half the long axis of the ellipse, i.e. the
    # orbit's "average" distance from Earth's center.
    a = (MU / n**2) ** (1 / 3)                          # semi-major axis, km
    e = float(row["ECCENTRICITY"])
    # Closest point to Earth's center = a(1-e), farthest = a(1+e).
    # Subtracting Earth's radius turns distance-from-center into altitude.
    return a * (1 - e) - EARTH_RADIUS, a * (1 + e) - EARTH_RADIUS


# sgp4 takes time as a Julian date split into two numbers: jd (whole days)
# and fr (fraction of a day). Splitting it keeps full precision, because one
# big number like 2461365.5 cannot hold milliseconds accurately.
jd, fr = jday(*START)
print(f"Time: {START[0]}-{START[1]:02d}-{START[2]:02d} {START[3]:02d}:{START[4]:02d}:{START[5]:02d} UTC\n")

# --- 1 + 2: one piece per group -------------------------------------------
for group in ["fengyun", "cosmos", "iridium"]:
    row = df[df["group"] == group].iloc[0]   # first piece of this group
    sat = make_satrec(row)
    # err: 0 means success; any other number is an sgp4 error code
    #      (for example 6 = the object has decayed into the atmosphere).
    # r:   position (x, y, z) in km from Earth's center.
    # v:   velocity (vx, vy, vz) in km/s.
    # x, y, z are in the TEME frame: an Earth-centered frame that does not
    # rotate with the Earth (it is fixed relative to the stars).
    err, r, v = sat.sgp4(jd, fr)
    r, v = np.array(r), np.array(v)
    # Length of the position vector = distance from Earth's center.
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
# SatrecArray packs all satellites together so sgp4 computes them in one call
# (in fast compiled code) instead of a slow Python loop over 2,680 objects.
sats = [make_satrec(row) for _, row in df.iterrows()]
arr = SatrecArray(sats)
# The array version takes arrays of times (here just one time) and returns:
#   e: error codes, shape (n_objects, n_times)
#   r: positions,   shape (n_objects, n_times, 3)
e, r, v = arr.sgp4(np.array([jd]), np.array([fr]))   # shapes (n, 1), (n, 1, 3)
e, r = e[:, 0], r[:, 0]       # only one time, so drop that dimension
good = e == 0                 # True for every object sgp4 computed successfully
# axis=1: take the length of each row (each object's x, y, z) separately.
alt = np.linalg.norm(r[good], axis=1) - EARTH_RADIUS

print(f"All pieces: {len(sats)}, sgp4 succeeded for {good.sum()}, failed for {(~good).sum()}")
if (~good).any():
    print(df.loc[~good, ["OBJECT_NAME", "NORAD_CAT_ID", "group"]].assign(error=e[~good]).to_string())
print(f"Altitude range: {alt.min():.0f} - {alt.max():.0f} km, median {np.median(alt):.0f} km")
