from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from pyproj import Transformer

parser = argparse.ArgumentParser()
parser.add_argument("--grid", type=int, default=500)
parser.add_argument("--alpha", type=float, default=6)
parser.add_argument("--beta", type=float, default=8)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"

OUT = DATA / "transport"
OUT.mkdir(parents=True, exist_ok=True)

pop = pd.read_csv(
    DATA / "population" / f"population_{args.grid}m.csv"
)

sites = pd.read_csv(
    DATA / "sites_all_with_okrugs.csv",
    dtype={"site_id": str}
)

G = ox.io.load_graphml(
    DATA / "roads/road_network.graphml"
)

# Перевод координат в проекцию графа
transformer = Transformer.from_crs(
    "EPSG:4326",
    G.graph["crs"],
    always_xy=True
)

px, py = transformer.transform(
    pop.lon.to_numpy(),
    pop.lat.to_numpy()
)

sx, sy = transformer.transform(
    sites.lon.to_numpy(),
    sites.lat.to_numpy()
)

# Привязка потребителей и моек к графу
pop_nodes, pop_snap = ox.distance.nearest_nodes(
    G, px, py, return_dist=True
)

site_nodes, site_snap = ox.distance.nearest_nodes(
    G, sx, sy, return_dist=True
)

print("Population cells:", len(pop))
print("Car washes:", len(sites))
print("Median population snap, m:",
      np.median(pop_snap))
print("Median wash snap, m:",
      np.median(site_snap))

# Стоимость проезда по каждому ребру
for u, v, k, edge in G.edges(keys=True, data=True):
    edge["cost"] = (
        args.alpha * float(edge["length"]) / 1000
        + args.beta * float(edge["travel_time"]) / 60
    )

# Из параллельных рёбер оставляем самое дешёвое
D = ox.convert.to_digraph(G, weight="cost")

nodes = list(D.nodes)
node_index = {node: i for i, node in enumerate(nodes)}

M = csr_matrix(nx.to_scipy_sparse_array(
    D,
    nodelist=nodes,
    weight="cost",
    format="csr",
    dtype=np.float64
))

M.indices = M.indices.astype(np.int32)
M.indptr = M.indptr.astype(np.int32)

R = M.T.tocsr()

pop_idx = np.array(
    [node_index[n] for n in pop_nodes]
)

site_idx = np.array(
    [node_index[n] for n in site_nodes]
)

C = np.full(
    (len(pop), len(sites)),
    np.inf,
    dtype=np.float32
)

for j, target in enumerate(site_idx):
    # Мойка -> потребители
    back = dijkstra(
        M, directed=True, indices=target
    )

    # Потребители -> мойка
    there = dijkstra(
        R, directed=True, indices=target
    )

    C[:, j] = (
        there[pop_idx] + back[pop_idx]
    )

    if (j + 1) % 25 == 0:
        print(f"Processed {j+1}/{len(sites)}")

path = OUT / (
    f"costs_{args.grid}m_"
    f"a{args.alpha:g}_b{args.beta:g}.npz"
)

np.savez_compressed(
    path,
    costs=C,
    population=pop.population.to_numpy(),
    cell_ids=pop.cell_id.astype(str).to_numpy(dtype=str),
    site_ids=sites.site_id.astype(str).to_numpy(dtype=str),
    population_snap_m=pop_snap,
    site_snap_m=site_snap,
    alpha=args.alpha,
    beta=args.beta
)

reachable = np.isfinite(C).any(axis=1)
served = pop.population.to_numpy()[reachable].sum()

print("\nTRANSPORT MATRIX READY")
print("Shape:", C.shape)
print("Finite pairs:", np.isfinite(C).mean())
print("Reachable population share:",
      served / pop.population.sum())
print("Saved:", path)
