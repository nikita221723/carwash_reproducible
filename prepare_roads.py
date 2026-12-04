from pathlib import Path
import osmnx as ox

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/processed/roads"
OUT.mkdir(parents=True, exist_ok=True)

PATH = OUT / "road_network.graphml"

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.requests_timeout = 180

# Исходная область:
# 37.30, 55.54, 37.90, 55.94

# Добавляем около 5 км с каждой стороны
BBOX = (37.22, 55.495, 37.98, 55.985)

if PATH.exists():
    G = ox.io.load_graphml(PATH)
else:
    G = ox.graph.graph_from_bbox(
        BBOX,
        network_type="drive_service",
        simplify=True,
        retain_all=False,
        truncate_by_edge=True
    )

    G = ox.routing.add_edge_speeds(
        G, fallback=40
    )

    G = ox.routing.add_edge_travel_times(G)

    G = ox.projection.project_graph(
        G, to_crs="EPSG:32637"
    )

    ox.io.save_graphml(G, PATH)

print("\nROAD NETWORK READY")
print("Nodes:", len(G.nodes))
print("Edges:", len(G.edges))
print("CRS:", G.graph["crs"])
print("Saved:", PATH)
