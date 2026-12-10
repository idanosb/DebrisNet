"""Build the debris close-approach graph from the merged data and the edges.

Nodes: every debris piece in data/debris_all.csv (2,680), named by NORAD_CAT_ID.
       Pieces with no close approach stay in the graph as isolated nodes.
Edges: every pair in data/edges.csv (closest approach <= 5 km in 7 days).
       Undirected, no weights; the encounter details are kept as attributes.

Node attributes:
  name, group (fengyun / cosmos / iridium), inclination_deg, eccentricity,
  raan_deg, bstar, perigee_km, apogee_km, mean_alt_km
Edge attributes:
  min_dist_km, tca_utc, rel_speed_km_s

Usage: python scripts/build_graph.py
       python scripts/build_graph.py --data <folder>   (another data folder, e.g. a snapshot)
Output: data/debris_graph.graphml   (load with nx.read_graphml)
"""
import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

# Paths are built from this file's location, so the script runs from any folder.
ROOT = Path(__file__).resolve().parent.parent

# --data picks another data folder (for example data/snapshots/2026-12-10);
# without it the script uses data/, as before.
parser = argparse.ArgumentParser(description="Build the close-approach graph.")
parser.add_argument("--data", default=ROOT / "data", type=Path,
                    help="data folder with debris_all.csv and edges.csv (default: data/)")
DATA_DIR = parser.parse_args().data.resolve()
NODES_IN = DATA_DIR / "debris_all.csv"    # from merge_data.py
EDGES_IN = DATA_DIR / "edges.csv"         # from find_edges.py
OUT = DATA_DIR / "debris_graph.graphml"

# Physical constants (WGS-84 values, the same Earth model sgp4 uses).
EARTH_RADIUS = 6378.137   # km, radius at the equator
MU = 398600.4418          # km^3/s^2, Earth's gravitational parameter (G * Earth mass)

nodes = pd.read_csv(NODES_IN)
edges = pd.read_csv(EDGES_IN)

# --- extra node attributes: altitudes -------------------------------------------
# Altitudes from the orbit shape: semi-major axis from mean motion (Kepler's
# third law), then the lowest and highest points of the ellipse.
# These columns are computed for all rows at once (pandas works on whole columns).
n = nodes["MEAN_MOTION"] * 2 * np.pi / 86400          # rev/day -> rad/s
# Kepler's third law: n^2 * a^3 = MU  ->  a = (MU / n^2)^(1/3), in km from
# Earth's center. a is the orbit's "average" radius (half the long axis).
a = (MU / n**2) ** (1 / 3)
# Perigee (lowest point) = a(1-e), apogee (highest point) = a(1+e), both from
# Earth's center; subtracting Earth's radius turns them into altitudes.
nodes["perigee_km"] = a * (1 - nodes["ECCENTRICITY"]) - EARTH_RADIUS
nodes["apogee_km"] = a * (1 + nodes["ECCENTRICITY"]) - EARTH_RADIUS
nodes["mean_alt_km"] = a - EARTH_RADIUS

# --- add the nodes ---------------------------------------------------------------
# One node per debris piece, all 2,680 of them, including pieces that end up
# with no edges (isolated nodes). The node's id is its NORAD_CAT_ID, and the
# keyword arguments become its attributes (read later with G.nodes[id]).
# float(...) and int(...) convert numpy number types to plain Python numbers,
# because the GraphML writer only accepts standard types.
G = nx.Graph()   # undirected: if A passed near B, then B passed near A
for row in nodes.itertuples(index=False):   # itertuples: one row at a time, as an object
    G.add_node(
        int(row.NORAD_CAT_ID),
        name=row.OBJECT_NAME,
        group=row.group,
        inclination_deg=float(row.INCLINATION),
        eccentricity=float(row.ECCENTRICITY),
        raan_deg=float(row.RA_OF_ASC_NODE),
        bstar=float(row.BSTAR),
        perigee_km=round(float(row.perigee_km), 1),
        apogee_km=round(float(row.apogee_km), 1),
        mean_alt_km=round(float(row.mean_alt_km), 1),
    )

# --- add the edges ---------------------------------------------------------------
# One edge per row of edges.csv, with the encounter details as attributes.
for row in edges.itertuples(index=False):
    a_id, b_id = int(row.norad_a), int(row.norad_b)
    # Safety check: G.add_edge would silently create a new node for an unknown
    # id. That would mean edges.csv and debris_all.csv are out of sync (for
    # example, one was regenerated and the other wasn't), so stop instead.
    if a_id not in G or b_id not in G:
        raise SystemExit(f"Edge {a_id}-{b_id} refers to a piece missing from {NODES_IN.name}")
    G.add_edge(a_id, b_id,
               min_dist_km=float(row.min_dist_km),
               tca_utc=row.tca_utc,
               rel_speed_km_s=float(row.rel_speed_km_s))

# --- save ------------------------------------------------------------------------
# GraphML is a standard XML format for graphs. It keeps all node and edge
# attributes, and networkx, Gephi and other tools can read it.
# Note: GraphML stores node ids as text; load with
# nx.read_graphml(path, node_type=int) to get them back as numbers.
nx.write_graphml(G, OUT)

# --- summary -----------------------------------------------------------------
# G.degree() yields (node, degree) pairs; keep just the degrees.
deg = np.array([d for _, d in G.degree()])
# Connected components = groups of nodes that can reach each other through
# edges. Sorted largest first, so components[0] is the largest one.
components = sorted(nx.connected_components(G), key=len, reverse=True)
non_trivial = [c for c in components if len(c) > 1]   # ignore single isolated nodes
print(f"Nodes: {G.number_of_nodes()}   Edges: {G.number_of_edges()}   "
      f"Density: {nx.density(G):.5f}")
print(f"Isolated nodes (no close approach): {int((deg == 0).sum())}")
print(f"Connected components with 2+ nodes: {len(non_trivial)}, "
      f"largest: {len(components[0])} nodes "
      f"({len(components[0]) / G.number_of_nodes():.1%} of all)")
print(f"Degree: mean {deg.mean():.2f}, median {np.median(deg):.0f}, max {deg.max()}")

# Size, mean degree and isolated count for each breakup event.
print("\nBy group:")
for g in ["fengyun", "cosmos", "iridium"]:
    members = [v for v, d in G.nodes(data=True) if d["group"] == g]
    gdeg = np.array([G.degree(v) for v in members])
    print(f"  {g:8s} {len(members):5d} nodes, mean degree {gdeg.mean():.2f}, "
          f"isolated {int((gdeg == 0).sum())}")

# Count edges by the pair of groups at their two ends. The pair is sorted so
# that (fengyun, cosmos) and (cosmos, fengyun) count as the same pair.
groups = nx.get_node_attributes(G, "group")   # dict: node id -> group
mix = pd.Series([tuple(sorted((groups[u], groups[v]))) for u, v in G.edges()]).value_counts()
print("\nEdges by group pair:")
for (g1, g2), count in mix.items():
    print(f"  {g1:8s} - {g2:8s} {count:5d}")

print(f"\nSaved -> {OUT.relative_to(ROOT)}")
