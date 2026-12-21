# DebrisNet: where everything is

Graph Algorithms course project by Shachar and Idan. A network of close approaches between orbital debris: nodes are debris from three breakups (Fengyun-1C, Cosmos 2251, Iridium 33, CelesTrak data), and an edge joins two pieces that pass within 5 km of each other in a 7-day `sgp4` propagation.

Most project docs are in Hebrew. Python on Windows here is `py`.

## Where to go

| Task | Go to |
|---|---|
| Research questions, scope, limitations | `research_questions.md` |
| Plan, who does what, submission checklist | `work_plan.md` |
| Rebuild a graph or add a week of data | `scripts/` (usage at the top of each script) and the section below |
| Analysis part A: structure, betweenness, harmonic (Idan) | `notebooks/analysis_idan.ipynb` |
| Analysis part B: eigenvector, Katz, PageRank, figures, 3D view, week comparison (Shachar) | `notebooks/analysis_shachar.ipynb` |
| Report | `report/report_draft.md` |
| Milestone deck and notes | `presentation/` |
| Original proposal | `project_proposal_draft.md` |

## Data

- `data/gp/`: raw CelesTrak downloads from 20.11.2026. These produce week 1: `data/debris_all.csv`, `data/edges.csv`, `data/debris_graph.graphml`.
- `data/snapshots/YYYY-MM-DD/`: later weeks, one folder per download, each laid out the same way (`gp/` plus the three output files).
- `data/satcat_partial.csv`: CelesTrak SATCAT extract, for the RCS (object size) attribute.

## Pipeline

Run from the repo root, in this order. Without arguments the scripts use `data/` (week 1).

1. `py scripts/merge_data.py --data <folder>`: merges the three `gp/` files and drops the parent satellites, writing `debris_all.csv`.
2. `py scripts/find_edges.py --data <folder> --start YYYY-MM-DD`: finds close approaches, writing `edges.csv`. Takes about 90 s. `--start` is the day after the download.
3. `py scripts/build_graph.py --data <folder>`: builds the graph, writing `debris_graph.graphml`, and prints a summary to check against.

To add a week: download the three files from `https://celestrak.org/NORAD/elements/gp.php?GROUP=<group>&FORMAT=csv` (groups `fengyun-1c-debris`, `cosmos-2251-debris`, `iridium-33-debris`) into `data/snapshots/<date>/gp/`, then run the three steps. CelesTrak blocks repeated downloads of the same file within about 2 hours, and only refreshes the data every few days.

## Rules that are easy to break

- **Don't rename or move anything under `data/`.** The notebooks load files from raw GitHub links, and Colab and the grader depend on those paths.
- The notebooks must run top to bottom in a fresh Colab with no changes: installs inside the notebook, a fixed `SEED`, a text cell before every code cell, and a numbered title on every figure (`Figure 6.3 - ...`).
- Work happens on the `dev` branch. `main` gets it through a pull request.
- The generated files (`debris_all.csv`, `edges.csv`, `debris_graph.graphml`) are rebuilt by the scripts. Don't edit them by hand.
