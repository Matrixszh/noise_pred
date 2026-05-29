from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon


@dataclass(frozen=True)
class GridSpec:
    cell_size_m: float = 250.0
    crs_projected: str = "auto"
    max_cells: int = 200_000


def _auto_projected_crs(points_wgs84: gpd.GeoDataFrame) -> str:
    pts = points_wgs84
    if pts.crs is None:
        pts = pts.set_crs("EPSG:4326", allow_override=True)
    pts = pts.to_crs("EPSG:4326")
    xmin, ymin, xmax, ymax = pts.total_bounds
    lon = float((xmin + xmax) / 2.0)
    lat = float((ymin + ymax) / 2.0)
    lon_span = float(xmax - xmin)
    if lon_span > 6.0:
        return "EPSG:3857"
    zone = int((lon + 180) // 6) + 1
    zone = max(1, min(zone, 60))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


def _resolve_grid_params(gdf: gpd.GeoDataFrame, *, spec: GridSpec) -> tuple[str, float]:
    crs_projected = spec.crs_projected
    if crs_projected == "auto":
        crs_projected = _auto_projected_crs(gdf)
    cell_size_m = float(spec.cell_size_m)
    return crs_projected, cell_size_m


def make_grid(gdf: gpd.GeoDataFrame, *, spec: GridSpec = GridSpec()) -> gpd.GeoDataFrame:
    crs_projected, cell_size_m = _resolve_grid_params(gdf, spec=spec)
    projected = gdf.to_crs(crs_projected)
    xmin, ymin, xmax, ymax = projected.total_bounds
    x_coords = np.arange(xmin, xmax + cell_size_m, cell_size_m)
    y_coords = np.arange(ymin, ymax + cell_size_m, cell_size_m)

    nx = max(0, len(x_coords) - 1)
    ny = max(0, len(y_coords) - 1)
    cells = nx * ny
    if cells > spec.max_cells and cells > 0:
        factor = int(np.ceil(np.sqrt(cells / float(spec.max_cells))))
        cell_size_m = cell_size_m * max(2, factor)
        x_coords = np.arange(xmin, xmax + cell_size_m, cell_size_m)
        y_coords = np.arange(ymin, ymax + cell_size_m, cell_size_m)

    polys: list[Polygon] = []
    ids: list[str] = []
    for i in range(len(x_coords) - 1):
        for j in range(len(y_coords) - 1):
            x0, x1 = x_coords[i], x_coords[i + 1]
            y0, y1 = y_coords[j], y_coords[j + 1]
            polys.append(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
            ids.append(f"{i}_{j}")
    grid = gpd.GeoDataFrame({"grid_id": ids}, geometry=polys, crs=crs_projected)
    return grid.to_crs(gdf.crs)


def aggregate_to_grid(
    points: gpd.GeoDataFrame,
    *,
    value_col: str = "noise_db",
    spec: GridSpec = GridSpec(),
) -> gpd.GeoDataFrame:
    crs_projected, _ = _resolve_grid_params(points, spec=spec)
    cell_size_m = float(spec.cell_size_m)
    pts = points.to_crs(crs_projected).copy()
    pts[value_col] = pd.to_numeric(pts[value_col], errors="coerce")
    pts = pts.dropna(subset=[value_col])
    if pts.empty:
        return gpd.GeoDataFrame({"grid_id": [], "n_obs": []}, geometry=[], crs=points.crs)

    x = pts.geometry.x.to_numpy(dtype="float64")
    y = pts.geometry.y.to_numpy(dtype="float64")
    cell_x = np.floor(x / cell_size_m).astype("int64")
    cell_y = np.floor(y / cell_size_m).astype("int64")
    pts["_cell_x"] = cell_x
    pts["_cell_y"] = cell_y

    agg = (
        pts.groupby(["_cell_x", "_cell_y"])[value_col]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .rename(
            columns={
                "count": "n_obs",
                "mean": f"{value_col}_mean",
                "median": f"{value_col}_median",
                "std": f"{value_col}_std",
            }
        )
    )
    agg["grid_id"] = agg["_cell_x"].astype("string") + "_" + agg["_cell_y"].astype("string")

    polys: list[Polygon] = []
    for cx, cy in zip(agg["_cell_x"].to_numpy(dtype="int64"), agg["_cell_y"].to_numpy(dtype="int64")):
        x0 = float(cx) * cell_size_m
        x1 = float(cx + 1) * cell_size_m
        y0 = float(cy) * cell_size_m
        y1 = float(cy + 1) * cell_size_m
        polys.append(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))

    out = gpd.GeoDataFrame(agg.drop(columns=["_cell_x", "_cell_y"]), geometry=polys, crs=crs_projected)
    for c in ["n_obs", f"{value_col}_mean", f"{value_col}_median", f"{value_col}_std"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.to_crs(points.crs)
