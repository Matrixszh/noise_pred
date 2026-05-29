from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from shapely.geometry import Point

from noisepred.config import ProjectPaths, default_paths
from noisepred.ingestion import extract_zip_to_raw, load_or_fetch_osm_context
from noisepred.io_utils import ensure_dir, read_tabular, write_parquet


@dataclass(frozen=True)
class NoiseSchema:
    timestamp_col: str
    lat_col: str
    lon_col: str
    noise_col: str


def _find_first(columns: list[str], patterns: list[str]) -> str | None:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in columns:
            if rx.fullmatch(c) or rx.search(c):
                return c
    return None


def is_station_month_schema(df: pd.DataFrame) -> bool:
    required = {"Station", "Year", "Month", "Day", "Night"}
    cols = {str(c) for c in df.columns}
    return required.issubset(cols)


_CITY_CENTROIDS = {
    "BEN": (12.9716, 77.5946),  # Bengaluru
    "CHE": (13.0827, 80.2707),  # Chennai
    "DEL": (28.6139, 77.2090),  # Delhi
    "HYD": (17.3850, 78.4867),  # Hyderabad
    "KOL": (22.5726, 88.3639),  # Kolkata
    "LUC": (26.8467, 80.9462),  # Lucknow
    "MUM": (19.0760, 72.8777),  # Mumbai
}

_CITY_NAMES = {
    "BEN": "Bengaluru",
    "CHE": "Chennai",
    "DEL": "Delhi",
    "HYD": "Hyderabad",
    "KOL": "Kolkata",
    "LUC": "Lucknow",
    "MUM": "Mumbai",
}


def station_month_to_points_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    station = df["Station"].astype("string")
    year = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    month = pd.to_numeric(df["Month"], errors="coerce").astype("Int64")
    day_val = pd.to_numeric(df["Day"], errors="coerce").astype("float64")
    night_val = pd.to_numeric(df["Night"], errors="coerce").astype("float64")
    day_limit = pd.to_numeric(df.get("DayLimit"), errors="coerce")
    night_limit = pd.to_numeric(df.get("NightLimit"), errors="coerce")

    base = pd.DataFrame(
        {
            "station": station,
            "station_prefix": station.str.slice(0, 3),
            "station_num": pd.to_numeric(station.str.extract(r"(\d+)$", expand=False), errors="coerce").fillna(0).astype(int),
            "year": year,
            "month": month,
            "day_noise_db": day_val,
            "night_noise_db": night_val,
            "day_limit_db": day_limit,
            "night_limit_db": night_limit,
        }
    )
    base = base.dropna(subset=["year", "month"])
    base["city"] = base["station_prefix"].map(_CITY_NAMES).fillna(base["station_prefix"]).astype("string")

    ts = pd.to_datetime(
        base[["year", "month"]].assign(day=1),
        utc=True,
        errors="coerce",
    )
    base["timestamp_month_utc"] = ts
    base = base.dropna(subset=["timestamp_month_utc"])

    long = base.melt(
        id_vars=[
            "station",
            "station_prefix",
            "station_num",
            "city",
            "year",
            "month",
            "timestamp_month_utc",
            "day_limit_db",
            "night_limit_db",
        ],
        value_vars=["day_noise_db", "night_noise_db"],
        var_name="period",
        value_name="noise_db",
    )
    long["period"] = long["period"].map({"day_noise_db": "day", "night_noise_db": "night"}).astype("string")
    long["noise_db"] = pd.to_numeric(long["noise_db"], errors="coerce")

    long["timestamp_utc"] = long["timestamp_month_utc"] + pd.to_timedelta(
        np.where(long["period"].eq("day").to_numpy(), 12, 0), unit="h"
    )
    long = long.drop(columns=["timestamp_month_utc"])
    long = long.dropna(subset=["timestamp_utc", "noise_db"])

    prefixes = long["station_prefix"].astype("string")
    base_lat = prefixes.map({k: v[0] for k, v in _CITY_CENTROIDS.items()}).astype("float64")
    base_lon = prefixes.map({k: v[1] for k, v in _CITY_CENTROIDS.items()}).astype("float64")
    stn = long["station_num"].to_numpy(dtype=int)
    dx = ((stn - 1) % 5 - 2) * 0.01
    dy = (((stn - 1) // 5) % 5 - 2) * 0.01
    long["latitude"] = (base_lat.to_numpy(dtype="float64") + dy).astype("float64")
    long["longitude"] = (base_lon.to_numpy(dtype="float64") + dx).astype("float64")

    unknown = ~prefixes.isin(list(_CITY_CENTROIDS.keys()))
    if bool(unknown.any()):
        long.loc[unknown, "latitude"] = 20.5937
        long.loc[unknown, "longitude"] = 78.9629

    gdf = gpd.GeoDataFrame(
        long,
        geometry=gpd.points_from_xy(long["longitude"], long["latitude"], crs="EPSG:4326"),
    )
    return gdf


def infer_noise_schema(df: pd.DataFrame) -> NoiseSchema:
    cols = list(df.columns)
    ts = _find_first(cols, [r"timestamp", r"datetime", r"date_time", r"date"])
    lat = _find_first(cols, [r"lat", r"latitude"])
    lon = _find_first(cols, [r"lon", r"lng", r"longitude"])
    noise = _find_first(cols, [r"laeq.*", r"noise.*db.*", r"sound.*level.*", r"db", r"l.*eq"])
    missing = [k for k, v in {"timestamp": ts, "lat": lat, "lon": lon, "noise": noise}.items() if v is None]
    if missing:
        raise ValueError(
            f"Could not infer required columns {missing}. Columns present: {cols}. "
            "Rename columns or provide a cleaned input file."
        )
    return NoiseSchema(timestamp_col=ts, lat_col=lat, lon_col=lon, noise_col=noise)


def standardize_timestamp_utc(s: pd.Series) -> pd.Series:
    if is_datetime64_any_dtype(s):
        ts = pd.to_datetime(s, utc=True)
    else:
        ts = pd.to_datetime(s, utc=True, errors="coerce", infer_datetime_format=True)
    return ts


def noise_points_gdf(df: pd.DataFrame, schema: NoiseSchema) -> gpd.GeoDataFrame:
    ts = standardize_timestamp_utc(df[schema.timestamp_col])
    out = df.copy()
    out["timestamp_utc"] = ts
    out["noise_db"] = pd.to_numeric(out[schema.noise_col], errors="coerce")
    out["latitude"] = pd.to_numeric(out[schema.lat_col], errors="coerce")
    out["longitude"] = pd.to_numeric(out[schema.lon_col], errors="coerce")
    out = out.dropna(subset=["timestamp_utc", "noise_db", "latitude", "longitude"])
    gdf = gpd.GeoDataFrame(
        out.drop(columns=[schema.timestamp_col, schema.noise_col, schema.lat_col, schema.lon_col]),
        geometry=gpd.GeoSeries(
            [Point(xy) for xy in zip(out["longitude"].to_numpy(), out["latitude"].to_numpy())],
            crs="EPSG:4326",
        ),
    )
    return gdf


def add_time_features(df: pd.DataFrame, *, timestamp_col: str = "timestamp_utc") -> pd.DataFrame:
    ts = pd.to_datetime(df[timestamp_col], utc=True)
    out = df.copy()
    out["hour"] = ts.dt.hour.astype("int16")
    out["day_of_week"] = ts.dt.dayofweek.astype("int16")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["is_rush_hour"] = ((out["hour"].between(7, 9)) | (out["hour"].between(16, 19))).astype("int8")
    out["date"] = ts.dt.date.astype("string")
    return out


def merge_weather_asof(
    noise_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    *,
    noise_ts: str = "timestamp_utc",
    weather_ts: str = "timestamp_utc",
    tolerance: pd.Timedelta = pd.Timedelta("2h"),
) -> pd.DataFrame:
    left = noise_df.sort_values(noise_ts).copy()
    right = weather_df.sort_values(weather_ts).copy()
    left[noise_ts] = pd.to_datetime(left[noise_ts], utc=True)
    right[weather_ts] = pd.to_datetime(right[weather_ts], utc=True)
    merged = pd.merge_asof(
        left,
        right,
        left_on=noise_ts,
        right_on=weather_ts,
        direction="nearest",
        tolerance=tolerance,
    )
    merged = merged.drop(columns=[weather_ts], errors="ignore")
    return merged


def _highway_weight(highway: str | None) -> float:
    if not highway:
        return 0.0
    weights = {
        "motorway": 6.0,
        "trunk": 5.0,
        "primary": 4.0,
        "secondary": 3.0,
        "tertiary": 2.0,
        "residential": 1.0,
    }
    return weights.get(highway, 1.0)


def add_osm_proxy_traffic_features(
    noise_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame,
    *,
    buffer_m: float = 250.0,
) -> gpd.GeoDataFrame:
    points = noise_gdf.to_crs("EPSG:27700").copy()
    roads = roads_gdf.to_crs("EPSG:27700")[["highway", "geometry"]].copy()
    buffers = points.geometry.buffer(buffer_m)

    roads_sindex = roads.sindex
    total_len = np.zeros(len(points), dtype="float64")
    weighted_len = np.zeros(len(points), dtype="float64")
    major_count = np.zeros(len(points), dtype="int32")

    major = {"motorway", "trunk", "primary", "secondary"}

    for i, buf in enumerate(buffers):
        cand_idx = list(roads_sindex.intersection(buf.bounds))
        if not cand_idx:
            continue
        cand = roads.iloc[cand_idx]
        clipped = cand[cand.intersects(buf)]
        if clipped.empty:
            continue
        lengths = clipped.length.to_numpy()
        total_len[i] = float(np.nansum(lengths))
        w = np.array([_highway_weight(h) for h in clipped["highway"].tolist()], dtype="float64")
        weighted_len[i] = float(np.nansum(lengths * w))
        major_count[i] = int(np.sum(clipped["highway"].isin(major)))

    out = points.copy()
    out["roads_len_m"] = total_len
    out["roads_weighted_len_m"] = weighted_len
    out["major_roads_count"] = major_count
    return out.to_crs(noise_gdf.crs)


def add_landuse_nearest(
    noise_gdf: gpd.GeoDataFrame,
    landuse_gdf: gpd.GeoDataFrame,
    *,
    max_dist_m: float = 500.0,
) -> gpd.GeoDataFrame:
    pts = noise_gdf.to_crs("EPSG:27700").copy()
    land = landuse_gdf.to_crs("EPSG:27700")[["landuse", "geometry"]].copy()
    joined = gpd.sjoin_nearest(
        pts,
        land,
        how="left",
        max_distance=max_dist_m,
        distance_col="landuse_dist_m",
    )
    joined = joined.drop(columns=["index_right"], errors="ignore")
    return joined.to_crs(noise_gdf.crs)


def basic_impute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c == "geometry":
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].fillna(out[c].median())
        else:
            out[c] = out[c].fillna("unknown")
    return out


def build_unified_dataset(
    noise_file: Path,
    *,
    weather_file: Path | None = None,
    include_osm: bool = True,
    paths: ProjectPaths | None = None,
    out_name: str = "unified_noise_dataset.parquet",
) -> gpd.GeoDataFrame:
    paths = paths or default_paths()
    ensure_dir(paths.data_processed)

    noise_df = read_tabular(noise_file)
    if is_station_month_schema(noise_df):
        noise_gdf = station_month_to_points_gdf(noise_df)
        include_osm = False
    else:
        schema = infer_noise_schema(noise_df)
        noise_gdf = noise_points_gdf(noise_df, schema)

    if weather_file is not None:
        weather_df = read_tabular(weather_file)
        if "timestamp_utc" not in weather_df.columns:
            ts_col = _find_first(list(weather_df.columns), [r"timestamp", r"datetime", r"dt"])
            if ts_col is None:
                raise ValueError("Could not find a timestamp column in weather data.")
            weather_df = weather_df.rename(columns={ts_col: "timestamp_utc"})
        weather_df["timestamp_utc"] = standardize_timestamp_utc(weather_df["timestamp_utc"])
        merged = merge_weather_asof(noise_gdf.drop(columns="geometry"), weather_df)
        noise_gdf = gpd.GeoDataFrame(merged, geometry=noise_gdf.geometry, crs=noise_gdf.crs)

    noise_gdf = add_time_features(noise_gdf)

    if include_osm:
        roads, landuse = load_or_fetch_osm_context(paths=paths)
        noise_gdf = add_osm_proxy_traffic_features(noise_gdf, roads)
        noise_gdf = add_landuse_nearest(noise_gdf, landuse)

    noise_gdf = basic_impute(noise_gdf)
    out_path = paths.data_processed / out_name
    write_parquet(noise_gdf.drop(columns="geometry").assign(geometry=noise_gdf.geometry.to_wkb()), out_path)
    return noise_gdf


def _parse_noise_class_midpoint(noise_class: str) -> float:
    s = str(noise_class).strip()
    if s.startswith(">="):
        v = float(s.replace(">=", ""))
        return v + 2.5
    if "-" in s:
        a, b = s.split("-", maxsplit=1)
        return (float(a) + float(b)) / 2.0
    return float(s)


def build_dataset_from_london_noise_zips(
    *,
    paths: ProjectPaths | None = None,
    include_osm: bool = True,
    sample_per_layer: int | None = 50_000,
    out_name: str = "unified_noise_dataset.parquet",
) -> gpd.GeoDataFrame:
    paths = paths or default_paths()
    ensure_dir(paths.data_processed)

    zip_files = [
        paths.data_raw / "Road_Lden_London.zip",
        paths.data_raw / "Rail_Lden_London.zip",
        paths.data_raw / "Road_Lnight_London.zip",
        paths.data_raw / "Rail_Lnight_London.zip",
        paths.data_raw / "Road_LAeq_16h_London.zip",
        paths.data_raw / "Rail_LAeq_16h_London.zip",
    ]
    existing = [p for p in zip_files if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No London noise zip files found in {paths.data_raw}")

    pieces: list[gpd.GeoDataFrame] = []
    for zp in existing:
        extract_zip_to_raw(zp, paths=paths)
        src = "road" if "Road_" in zp.name else "rail"
        metric = "laeq_16h" if "LAeq_16h" in zp.name else ("lden" if "Lden" in zp.name else "lnight")
        layer = gpd.read_file(f"zip://{zp.as_posix()}")
        if "NoiseClass" not in layer.columns:
            raise ValueError(f"Expected NoiseClass column in {zp}")
        layer = layer[["NoiseClass", "geometry"]].copy()
        if sample_per_layer is not None and len(layer) > sample_per_layer:
            layer = layer.sample(n=sample_per_layer, random_state=42)
        layer["noise_db"] = layer["NoiseClass"].map(_parse_noise_class_midpoint).astype("float32")
        layer = layer.drop(columns=["NoiseClass"])
        layer["source"] = src
        layer["metric"] = metric
        layer = layer.set_crs("EPSG:27700", allow_override=True)
        layer["geometry"] = layer.geometry.centroid
        layer = layer.to_crs("EPSG:4326")
        layer["longitude"] = layer.geometry.x.astype("float64")
        layer["latitude"] = layer.geometry.y.astype("float64")
        layer["timestamp_utc"] = pd.Timestamp("2025-01-01T00:00:00Z")
        pieces.append(layer)

    noise_gdf = pd.concat(pieces, ignore_index=True)
    noise_gdf = gpd.GeoDataFrame(noise_gdf, geometry="geometry", crs="EPSG:4326")
    noise_gdf = add_time_features(noise_gdf)

    if include_osm:
        roads, landuse = load_or_fetch_osm_context(paths=paths)
        noise_gdf = add_osm_proxy_traffic_features(noise_gdf, roads)
        noise_gdf = add_landuse_nearest(noise_gdf, landuse)

    noise_gdf = basic_impute(noise_gdf)
    out_path = paths.data_processed / out_name
    write_parquet(noise_gdf.drop(columns="geometry").assign(geometry=noise_gdf.geometry.to_wkb()), out_path)
    return noise_gdf
