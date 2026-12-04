from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds, Window
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/raw/population/russia_2025.tif"
OUT = ROOT / "data/processed/population"
OUT.mkdir(parents=True, exist_ok=True)

# Границы исходного сбора автомоек
SOUTH, WEST, NORTH, EAST = 55.54, 37.30, 55.94, 37.90

GRID_SIZES = [100, 250, 500, 1000]

to_metric = Transformer.from_crs(
    "EPSG:4326", "EPSG:32637", always_xy=True
)
to_geo = Transformer.from_crs(
    "EPSG:32637", "EPSG:4326", always_xy=True
)

# Читаем только нужную часть растра
with rasterio.open(SOURCE) as src:
    print("CRS:", src.crs)
    print("Resolution:", src.res)

    assert src.crs.to_epsg() == 4326

    w = from_bounds(
        WEST, SOUTH, EAST, NORTH,
        transform=src.transform
    )

    c0 = int(np.floor(w.col_off))
    r0 = int(np.floor(w.row_off))
    c1 = int(np.ceil(w.col_off + w.width))
    r1 = int(np.ceil(w.row_off + w.height))

    window = Window(c0, r0, c1-c0, r1-r0)
    window = window.intersection(
        Window(0, 0, src.width, src.height)
    )

    raster = src.read(1, window=window, masked=True)
    transform = src.window_transform(window)

values = raster.filled(0).astype(float)

rows, cols = np.where(
    np.isfinite(values) & (values > 0)
)
population = values[rows, cols]

lon, lat = rasterio.transform.xy(
    transform, rows, cols, offset="center"
)

lon = np.asarray(lon)
lat = np.asarray(lat)

# Оставляем пиксели внутри территории
inside = (
    (lat >= SOUTH) & (lat <= NORTH)
    & (lon >= WEST) & (lon <= EAST)
)

lon = lon[inside]
lat = lat[inside]
population = population[inside]

assert len(population) > 0

# Переводим координаты в метры
x, y = to_metric.transform(lon, lat)

pixels = pd.DataFrame({
    "x_m": x,
    "y_m": y,
    "population": population
})

total_population = pixels["population"].sum()

print("Positive pixels:", len(pixels))
print(f"Total population: {total_population:,.0f}")

# Агрегируем население в метрические клетки
for h in GRID_SIZES:
    df = pixels.copy()

    df["gx"] = np.floor(df["x_m"] / h).astype(int)
    df["gy"] = np.floor(df["y_m"] / h).astype(int)

    df["wx"] = df["x_m"] * df["population"]
    df["wy"] = df["y_m"] * df["population"]

    grid = df.groupby(["gx", "gy"], as_index=False).agg(
        population=("population", "sum"),
        wx=("wx", "sum"),
        wy=("wy", "sum")
    )

    # Центр спроса, взвешенный по населению
    grid["x_m"] = grid["wx"] / grid["population"]
    grid["y_m"] = grid["wy"] / grid["population"]

    grid["lon"], grid["lat"] = to_geo.transform(
        grid["x_m"].to_numpy(),
        grid["y_m"].to_numpy()
    )

    grid["cell_id"] = (
        str(h) + "_"
        + grid["gx"].astype(str) + "_"
        + grid["gy"].astype(str)
    )

    grid["grid_size_m"] = h
    grid["demand_weight"] = (
        grid["population"] / total_population
    )

    grid = grid[[
        "cell_id", "grid_size_m", "gx", "gy",
        "lat", "lon", "x_m", "y_m",
        "population", "demand_weight"
    ]]

    assert np.isclose(
        grid["population"].sum(),
        total_population
    )

    path = OUT / f"population_{h}m.csv"
    grid.to_csv(path, index=False)

    print(
        f"Grid {h:4d} m | "
        f"Cells: {len(grid):6d} | "
        f"Population: {grid.population.sum():,.0f}"
    )

    if h == 500:
        grid.to_csv(
            OUT / "population_grid.csv",
            index=False
        )

print("DONE")
