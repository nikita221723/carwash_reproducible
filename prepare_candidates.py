from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox

from scipy.spatial import cKDTree
from pyproj import Transformer

DATA = Path("data/processed")
OUT = DATA / "candidates"
OUT.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:32637"

BBOX = (37.30, 55.54, 37.90, 55.94)

GRID_SIZE = 1000
MAX_LANDUSE_DISTANCE = 100
MIN_WASH_DISTANCE = 100

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.requests_timeout = 180

# 1. Загружаем существующий дорожный граф
G = ox.io.load_graphml(
    DATA / "roads/road_network.graphml"
)

# 2. Основная сильно связная компонента
main_component = max(
    nx.strongly_connected_components(G),
    key=len
)

print("Main SCC nodes:", len(main_component))

# 3. Оставляем узлы около локальных дорог
allowed = {
    "service",
    "residential",
    "unclassified",
    "living_street",
    "tertiary",
    "secondary"
}

local_nodes = set()

for u, v, edge in G.edges(data=True):

    highway = edge.get("highway", [])

    if isinstance(highway, str):
        highway = [highway]

    if allowed.intersection(highway):
        local_nodes.update([u, v])

eligible = sorted(main_component & local_nodes)

nodes = pd.DataFrame({
    "node_id": eligible,
    "x_m": [G.nodes[n]["x"] for n in eligible],
    "y_m": [G.nodes[n]["y"] for n in eligible]
})

nodes = gpd.GeoDataFrame(
    nodes,
    geometry=gpd.points_from_xy(
        nodes.x_m, nodes.y_m
    ),
    crs=CRS
)

geo = nodes.to_crs("EPSG:4326")

nodes["lon"] = geo.geometry.x
nodes["lat"] = geo.geometry.y

west, south, east, north = BBOX

nodes = nodes.loc[
    nodes.lon.between(west, east)
    & nodes.lat.between(south, north)
].copy()

print("Eligible road nodes:", len(nodes))

# 4. Коммерческие и промышленные зоны
landuse_path = OUT / "landuse.geojson"

if landuse_path.exists():

    landuse = gpd.read_file(
        landuse_path
    ).to_crs(CRS)

else:

    landuse = ox.features.features_from_bbox(
        BBOX,
        tags={
            "landuse": [
                "industrial",
                "commercial",
                "retail"
            ]
        }
    )

    landuse = landuse.loc[
        landuse.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        )
    ].copy()

    landuse = landuse[
        ["landuse", "geometry"]
    ].reset_index(drop=True).to_crs(CRS)

    landuse.to_file(
        landuse_path, driver="GeoJSON"
    )

print("Landuse polygons:", len(landuse))

# 5. Расстояние до подходящих территорий
nodes = gpd.sjoin_nearest(
    nodes,
    landuse[["landuse", "geometry"]],
    how="inner",
    max_distance=MAX_LANDUSE_DISTANCE,
    distance_col="distance_to_landuse_m"
)

nodes = nodes.drop_duplicates("node_id")

print("Nodes near eligible landuse:", len(nodes))

# 6. Исключаем непосредственную близость
# к уже существующим автомойкам
sites = pd.read_csv(
    DATA / "sites_all_with_okrugs.csv"
)

sites_geo = gpd.GeoDataFrame(
    sites,
    geometry=gpd.points_from_xy(
        sites.lon, sites.lat
    ),
    crs="EPSG:4326"
).to_crs(CRS)

wash_tree = cKDTree(
    np.column_stack([
        sites_geo.geometry.x,
        sites_geo.geometry.y
    ])
)

nodes["distance_to_wash_m"], _ = wash_tree.query(
    nodes[["x_m", "y_m"]].to_numpy()
)

nodes = nodes.loc[
    nodes.distance_to_wash_m >= MIN_WASH_DISTANCE
].copy()

print("Nodes after wash-distance filter:", len(nodes))

# 7. Независимая сетка предложения
nodes["gx"] = (
    nodes.x_m // GRID_SIZE
).astype(int)

nodes["gy"] = (
    nodes.y_m // GRID_SIZE
).astype(int)

cx = (nodes.gx + 0.5) * GRID_SIZE
cy = (nodes.gy + 0.5) * GRID_SIZE

nodes["distance_to_cell_center"] = np.hypot(
    nodes.x_m - cx,
    nodes.y_m - cy
)

# Один кандидат на клетку:
# ближайший допустимый узел к центру
candidates = (
    nodes.sort_values([
        "gx",
        "gy",
        "distance_to_cell_center",
        "node_id"
    ])
    .drop_duplicates(["gx", "gy"])
    .reset_index(drop=True)
)

candidates["site_id"] = [
    f"C{i+1:04d}"
    for i in range(len(candidates))
]

cols = [
    "site_id",
    "node_id",
    "lon",
    "lat",
    "x_m",
    "y_m",
    "gx",
    "gy",
    "landuse",
    "distance_to_landuse_m",
    "distance_to_wash_m"
]

assert len(candidates) > 0
assert candidates.node_id.is_unique

candidates[cols].to_csv(
    OUT / "candidates.csv",
    index=False
)

print("\nCANDIDATES READY")
print("Candidates:", len(candidates))
print(candidates.landuse.value_counts())
print("Saved:", OUT / "candidates.csv")
