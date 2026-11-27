# DebrisNet

A network analysis of close approaches among orbital debris (Graph Algorithms course project).

Nodes are debris objects (Fengyun-1C, Cosmos 2251 and Iridium 33 breakup debris, CelesTrak GP data); an edge connects two objects whose minimum distance falls below 5 km within a 7-day SGP4 propagation window.

## Structure
- `data/` – GP orbital element snapshots and merged catalog
- `scripts/` – data preparation and propagation scripts
