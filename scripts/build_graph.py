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
Output: data/debris_graph.graphml   (load with nx.read_graphml)
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NODES_IN = ROOT / "data" / "debris_all.csv"
EDGES_IN = ROOT / "data" / "edges.csv"
OUT = ROOT / "data" / "debris_graph.graphml"

EARTH_RADIUS = 6378.137   # km
MU = 398600.4418          # km^3/s^2

nodes = pd.read_csv(NODES_IN)
edges = pd.read_csv(EDGES_IN)

# Altitudes from the orbit shape: semi-major axis from mean motion (Kepler's
# third law), then the lowest and highest points of the ellipse.
n = nodes["MEAN_MOTION"] * 2 * np.pi / 86400          # rev/day -> rad/s
a = (MU / n**2) ** (1 / 3)
nodes["perigee_km"] = a * (1 - nodes["ECCENTRICITY"]) - EARTH_RADIUS
nodes["apogee_km"] = a * (1 + nodes["ECCENTRICITY"]) - EARTH_RADIUS
nodes["mean_alt_km"] = a - EARTH_RADIUS

G = nx.Graph()
for row in nodes.itertuples(index=False):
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

for row in edges.itertuples(index=False):
    a_id, b_id = int(row.norad_a), int(row.norad_b)
    if a_id not in G or b_id not in G:
        raise SystemExit(f"Edge {a_id}-{b_id} refers to a piece missing from {NODES_IN.name}")
    G.add_edge(a_id, b_id,
               min_dist_km=float(row.min_dist_km),
               tca_utc=row.tca_utc,
               rel_speed_km_s=float(row.rel_speed_km_s))

nx.write_graphml(G, OUT)

# --- summary -----------------------------------------------------------------
deg = np.array([d for _, d in G.degree()])
components = sorted(nx.connected_components(G), key=len, reverse=True)
non_trivial = [c for c in components if len(c) > 1]
print(f"Nodes: {G.number_of_nodes()}   Edges: {G.number_of_edges()}   "
      f"Density: {nx.density(G):.5f}")
print(f"Isolated nodes (no close approach): {int((deg == 0).sum())}")
print(f"Connected components with 2+ nodes: {len(non_trivial)}, "
      f"largest: {len(components[0])} nodes "
      f"({len(components[0]) / G.number_of_nodes():.1%} of all)")
print(f"Degree: mean {deg.mean():.2f}, median {np.median(deg):.0f}, max {deg.max()}")

print("\nBy group:")
for g in ["fengyun", "cosmos", "iridium"]:
    members = [v for v, d in G.nodes(data=True) if d["group"] == g]
    gdeg = np.array([G.degree(v) for v in members])
    print(f"  {g:8s} {len(members):5d} nodes, mean degree {gdeg.mean():.2f}, "
          f"isolated {int((gdeg == 0).sum())}")

groups = nx.get_node_attributes(G, "group")
mix = pd.Series([tuple(sorted((groups[u], groups[v]))) for u, v in G.edges()]).value_counts()
print("\nEdges by group pair:")
for (g1, g2), count in mix.items():
    print(f"  {g1:8s} - {g2:8s} {count:5d}")

print(f"\nSaved -> {OUT.relative_to(ROOT)}")
