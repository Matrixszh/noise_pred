from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import geopandas as gpd
import pandas as pd
import requests
import zipfile
from shapely.geometry import LineString, Point, Polygon

from noisepred.config import ProjectPaths, default_paths
from noisepred.io_utils import download_to_file, ensure_dir, env, write_json, write_parquet


@dataclass(frozen=True)
class LondonBBox:
    west: float = -0.5103
    south: float = 51.2868
    east: float = 0.3340
    north: float = 51.6919

    def to_overpass_bbox(self) -> str:
        return f"{self.south},{self.west},{self.north},{self.east}"

    def to_polygon(self) -> Polygon:
        return Polygon(
            [
                (self.west, self.south),
                (self.east, self.south),
                (self.east, self.north),
                (self.west, self.north),
                (self.west, self.south),
            ]
        )


def download_london_datastore_file(
    url: str,
    *,
    out_name: str | None = None,
    paths: ProjectPaths | None = None,
) -> Path:
    paths = paths or default_paths()
    ensure_dir(paths.data_raw)
    out_name = out_name or Path(url).name
    return download_to_file(url, paths.data_raw / out_name)


OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
]


def _overpass_post(query: str, *, timeout_s: int = 180) -> dict:
    headers = {"User-Agent": "noise-pred/0.1 (academic research)", "Accept": "application/json"}
    last_err: Exception | None = None
    for url in OVERPASS_URLS:
        try:
            r = requests.post(url, data={"data": query}, headers=headers, timeout=timeout_s)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    raise RuntimeError("All Overpass endpoints failed") from last_err


def _overpass_lines_to_gdf(elements: list[dict]) -> gpd.GeoDataFrame:
    rows: list[dict] = []
    for el in elements:
        if el.get("type") != "way":
            continue
        coords = [(n["lon"], n["lat"]) for n in el.get("geometry", [])]
        if len(coords) < 2:
            continue
        rows.append(
            {
                "osm_id": el.get("id"),
                "highway": (el.get("tags") or {}).get("highway"),
                "name": (el.get("tags") or {}).get("name"),
                "geometry": LineString(coords),
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return gdf


def _overpass_polygons_to_gdf(elements: list[dict]) -> gpd.GeoDataFrame:
    rows: list[dict] = []
    for el in elements:
        if el.get("type") != "way":
            continue
        coords = [(n["lon"], n["lat"]) for n in el.get("geometry", [])]
        if len(coords) < 4:
            continue
        if coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        tags = el.get("tags") or {}
        rows.append(
            {
                "osm_id": el.get("id"),
                "landuse": tags.get("landuse") or tags.get("natural") or tags.get("leisure"),
                "name": tags.get("name"),
                "geometry": poly,
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return gdf


def fetch_osm_roads(
    *,
    bbox: LondonBBox | None = None,
    highway_values: Iterable[str] | None = None,
    paths: ProjectPaths | None = None,
    out_basename: str = "osm_roads_london",
) -> gpd.GeoDataFrame:
    paths = paths or default_paths()
    bbox = bbox or LondonBBox()
    highway_values = list(
        highway_values
        or [
            "motorway",
            "trunk",
            "primary",
            "secondary",
            "tertiary",
            "residential",
        ]
    )
    hv = "|".join(highway_values)
    query = f"""
    [out:json][timeout:180];
    (
      way["highway"~"{hv}"]({bbox.to_overpass_bbox()});
    );
    out body geom;
    """
    data = _overpass_post(query)
    raw_path = paths.data_raw / f"{out_basename}.overpass.json"
    write_json(data, raw_path)
    gdf = _overpass_lines_to_gdf(data.get("elements", []))
    out_path = paths.data_processed / f"{out_basename}.parquet"
    write_parquet(gdf.drop(columns="geometry").assign(geometry=gdf.geometry.to_wkb()), out_path)
    return gdf


def fetch_osm_landuse(
    *,
    bbox: LondonBBox | None = None,
    paths: ProjectPaths | None = None,
    out_basename: str = "osm_landuse_london",
) -> gpd.GeoDataFrame:
    paths = paths or default_paths()
    bbox = bbox or LondonBBox()
    query = f"""
    [out:json][timeout:180];
    (
      way["landuse"]({bbox.to_overpass_bbox()});
      way["natural"]({bbox.to_overpass_bbox()});
      way["leisure"]({bbox.to_overpass_bbox()});
    );
    out body geom;
    """
    data = _overpass_post(query)
    raw_path = paths.data_raw / f"{out_basename}.overpass.json"
    write_json(data, raw_path)
    gdf = _overpass_polygons_to_gdf(data.get("elements", []))
    out_path = paths.data_processed / f"{out_basename}.parquet"
    write_parquet(gdf.drop(columns="geometry").assign(geometry=gdf.geometry.to_wkb()), out_path)
    return gdf


def fetch_openweather_forecast(
    *,
    api_key: str | None = None,
    lat: float = 51.5072,
    lon: float = -0.1276,
    units: Literal["metric", "imperial", "standard"] = "metric",
    paths: ProjectPaths | None = None,
    out_basename: str = "openweather_forecast_london",
) -> pd.DataFrame:
    paths = paths or default_paths()
    api_key = api_key or env("OPENWEATHER_API_KEY")
    if not api_key:
        raise RuntimeError("OpenWeatherMap API key not found. Set OPENWEATHER_API_KEY.")
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": units}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    raw_path = paths.data_raw / f"{out_basename}.json"
    write_json(data, raw_path)

    rows: list[dict] = []
    for item in data.get("list", []):
        ts = dt.datetime.fromtimestamp(item["dt"], tz=dt.timezone.utc)
        main = item.get("main") or {}
        wind = item.get("wind") or {}
        rain = item.get("rain") or {}
        snow = item.get("snow") or {}
        rows.append(
            {
                "timestamp_utc": ts,
                "temp": main.get("temp"),
                "feels_like": main.get("feels_like"),
                "humidity": main.get("humidity"),
                "pressure": main.get("pressure"),
                "wind_speed": wind.get("speed"),
                "wind_deg": wind.get("deg"),
                "rain_3h": rain.get("3h"),
                "snow_3h": snow.get("3h"),
                "clouds_pct": (item.get("clouds") or {}).get("all"),
            }
        )
    df = pd.DataFrame(rows).sort_values("timestamp_utc")
    out_path = paths.data_processed / f"{out_basename}.parquet"
    write_parquet(df, out_path)
    return df


def load_processed_geoparquet_wkb(path: Path, *, geometry_col: str = "geometry") -> gpd.GeoDataFrame:
    df = pd.read_parquet(path)
    gseries = gpd.GeoSeries.from_wkb(df[geometry_col], crs="EPSG:4326")
    df = df.drop(columns=[geometry_col])
    return gpd.GeoDataFrame(df, geometry=gseries)


def load_or_fetch_osm_context(*, paths: ProjectPaths | None = None) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    paths = paths or default_paths()
    roads_path = paths.data_processed / "osm_roads_london.parquet"
    landuse_path = paths.data_processed / "osm_landuse_london.parquet"
    if roads_path.exists():
        roads = load_processed_geoparquet_wkb(roads_path)
    else:
        roads = fetch_osm_roads(paths=paths)
    if landuse_path.exists():
        landuse = load_processed_geoparquet_wkb(landuse_path)
    else:
        landuse = fetch_osm_landuse(paths=paths)
    return roads, landuse


def extract_zip_to_raw(
    zip_path: Path,
    *,
    subdir: str = "extracted",
    paths: ProjectPaths | None = None,
) -> Path:
    paths = paths or default_paths()
    out_dir = paths.data_raw / subdir / zip_path.stem
    ensure_dir(out_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return out_dir
