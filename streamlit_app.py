from __future__ import annotations

from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st

from noisepred.config import ProjectPaths, default_paths
from noisepred.io_utils import read_tabular
from noisepred.modeling import load_model, predict
from noisepred.preprocessing import is_station_month_schema, station_month_to_points_gdf
from noisepred.spatial import GridSpec, aggregate_to_grid


@st.cache_data(show_spinner=False)
def load_unified_from_parquet(path: Path) -> gpd.GeoDataFrame:
    df = pd.read_parquet(path)
    geom = gpd.GeoSeries.from_wkb(df["geometry"], crs="EPSG:4326")
    df = df.drop(columns=["geometry"])
    return gpd.GeoDataFrame(df, geometry=geom)


def folium_to_html(m: folium.Map, *, height: int = 520) -> None:
    from streamlit.components.v1 import html

    html(m.get_root().render(), height=height, scrolling=False)


def main() -> None:
    st.set_page_config(page_title="Urban Noise Prediction", layout="wide")
    paths = default_paths()
    if not (paths.root / "streamlit_app.py").exists():
        paths = ProjectPaths(root=Path(__file__).resolve().parent)

    st.title("Urban Noise Prediction & Visual Analytics")

    left, right = st.columns([0.35, 0.65], gap="large")

    with left:
        st.subheader("Data")
        dataset_path = paths.data_processed / "unified_noise_dataset.parquet"
        dataset_hint = "Build a dataset via: python -m noisepred.cli build-dataset data/raw/station_month.csv --no-osm"
        uploaded = st.file_uploader("Upload a unified dataset (Parquet/CSV/JSON)", type=["parquet", "csv", "json"])
        if uploaded is not None:
            tmp = paths.artifacts / "tmp_upload" / uploaded.name
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(uploaded.getbuffer())
            df = read_tabular(tmp)
            if is_station_month_schema(df):
                gdf = station_month_to_points_gdf(df)
            elif "geometry" in df.columns and df["geometry"].dtype != object:
                gdf = gpd.GeoDataFrame(df)
            elif "longitude" in df.columns and "latitude" in df.columns:
                gdf = gpd.GeoDataFrame(
                    df,
                    geometry=gpd.points_from_xy(df["longitude"], df["latitude"], crs="EPSG:4326"),
                )
            else:
                st.error("Uploaded file must contain geometry or latitude/longitude columns.")
                st.stop()
        elif dataset_path.exists():
            gdf = load_unified_from_parquet(dataset_path)
        else:
            st.info(f"No processed dataset found. {dataset_hint}")
            st.stop()

        st.caption(f"Rows: {len(gdf):,}")

        if "city" not in gdf.columns:
            if "station_prefix" in gdf.columns:
                gdf["city"] = (
                    gdf["station_prefix"]
                    .map(
                        {
                            "BEN": "Bengaluru",
                            "CHE": "Chennai",
                            "DEL": "Delhi",
                            "HYD": "Hyderabad",
                            "KOL": "Kolkata",
                            "LUC": "Lucknow",
                            "MUM": "Mumbai",
                        }
                    )
                    .fillna(gdf["station_prefix"])
                    .astype("string")
                )
            else:
                gdf["city"] = "unknown"

        st.subheader("City")
        city_options = sorted([c for c in gdf["city"].dropna().astype("string").unique().tolist()])
        selected_cities = st.multiselect("City", options=city_options, default=city_options)
        if "station" in gdf.columns:
            station_options = sorted([s for s in gdf.loc[gdf["city"].isin(selected_cities), "station"].dropna().astype("string").unique().tolist()])
            selected_stations = st.multiselect("Station", options=station_options, default=station_options)
        else:
            selected_stations = None

        ts_all = pd.to_datetime(gdf["timestamp_utc"], utc=True, errors="coerce").dropna()
        ts_min = ts_all.min()
        ts_max = ts_all.max()
        is_monthly = bool((ts_all.dt.day.nunique() == 1) and (int(ts_all.dt.day.iloc[0]) == 1))
        if is_monthly:
            periods = sorted(ts_all.dt.to_period("M").unique().tolist())
            period_labels = [str(p) for p in periods]
            sel_start, sel_end = st.select_slider("Month range", options=period_labels, value=(period_labels[0], period_labels[-1]))
            p0 = pd.Period(sel_start, freq="M")
            p1 = pd.Period(sel_end, freq="M")
            start = p0.start_time.date()
            end = p1.end_time.date()
        else:
            date_range = st.date_input("Date range", value=(ts_min.date(), ts_max.date()))
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start, end = date_range
            else:
                start, end = ts_min.date(), ts_max.date()

        hours = st.slider("Hour (UTC)", 0, 23, (0, 23))

        st.subheader("Model")
        models_dir = paths.models_dir
        available_models = []
        if models_dir.exists():
            available_models = sorted([p for p in models_dir.glob("*_model.joblib")])
        selected_model = st.selectbox(
            "Model (optional)",
            options=[None] + available_models,
            format_func=lambda p: "None" if p is None else p.name,
        )

    df = gdf.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    mask = (
        (df["city"].isin(selected_cities))
        & (df["timestamp_utc"].dt.date >= start)
        & (df["timestamp_utc"].dt.date <= end)
        & (df["hour"].between(hours[0], hours[1]))
    )
    if selected_stations is not None:
        mask = mask & df["station"].isin(selected_stations)
    df = df.loc[mask].copy()
    if df.empty:
        st.warning("No rows match the selected filters.")
        st.stop()

    if selected_model is not None:
        bundle = load_model(Path(selected_model))
        base = df.drop(columns=["geometry"]).copy()
        with st.spinner("Computing predictions..."):
            preds = predict(bundle, base)
        df["pred_noise_db"] = preds
        map_value_options = ["noise_db", "pred_noise_db"]
    else:
        map_value_options = ["noise_db"]

    value_col = st.selectbox("Map value", options=map_value_options, index=len(map_value_options) - 1)

    with right:
        st.subheader("Spatial heatmap")
        grid_sizes = [100, 250, 500, 1000]
        requested_cell_size = st.select_slider("Grid cell size (m)", options=grid_sizes, value=250)
        cell_size = requested_cell_size
        grid = None
        for _ in range(len(grid_sizes)):
            grid_spec = GridSpec(cell_size_m=cell_size)
            with st.spinner("Aggregating to grid..."):
                grid = aggregate_to_grid(df, value_col=value_col, spec=grid_spec)
            grid = grid[grid["n_obs"].fillna(0) > 0].copy()
            if len(grid) <= 12000 or cell_size == grid_sizes[-1]:
                break
            cell_size = grid_sizes[min(grid_sizes.index(cell_size) + 1, len(grid_sizes) - 1)]
        if cell_size != requested_cell_size:
            st.warning(f"Grid was auto-increased to {cell_size}m to keep the map responsive.")

        center = [float(df["latitude"].mean()), float(df["longitude"].mean())]

        m = folium.Map(location=center, zoom_start=11, tiles="CartoDB positron")
        vals = grid[f"{value_col}_mean"].to_numpy()
        vmin = float(np.nanpercentile(vals, 5)) if np.isfinite(vals).any() else 0.0
        vmax = float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else 1.0

        def style_fn(feature: dict) -> dict:
            v = feature["properties"].get(f"{value_col}_mean")
            if v is None or not np.isfinite(v):
                return {"fillOpacity": 0.0, "weight": 0.0}
            t = (float(v) - vmin) / (vmax - vmin + 1e-9)
            color = px_color_scale(t)
            return {"fillColor": color, "color": "#333333", "weight": 0.3, "fillOpacity": 0.65}

        folium.GeoJson(
            grid.to_json(),
            style_function=style_fn,
            tooltip=folium.GeoJsonTooltip(fields=["grid_id", "n_obs", f"{value_col}_mean"]),
        ).add_to(m)
        folium.LayerControl().add_to(m)
        folium_to_html(m)

        st.subheader("Time series")
        freq_label = st.selectbox("Time aggregation", options=["Monthly", "Daily", "Hourly"], index=0)
        freq = {"Monthly": "MS", "Daily": "D", "Hourly": "h"}[freq_label]
        ts = df.copy()
        ts["timestamp_utc"] = pd.to_datetime(ts["timestamp_utc"], utc=True, errors="coerce")
        ts = ts.dropna(subset=["timestamp_utc"])
        ts = ts.groupby(pd.Grouper(key="timestamp_utc", freq=freq))[value_col].mean(numeric_only=True).reset_index()
        ts["timestamp_utc"] = ts["timestamp_utc"].dt.tz_convert(None)
        if ts.empty or not np.isfinite(pd.to_numeric(ts[value_col], errors="coerce")).any():
            st.info("No values available for the time series with the current filters.")
        else:
            st.line_chart(ts.set_index("timestamp_utc")[value_col])

        report_path = paths.reports_dir / "training_report.json"
        if report_path.exists():
            st.subheader("Model performance")
            st.json(report_path.read_text(encoding="utf-8"))


def px_color_scale(t: float) -> str:
    t = float(np.clip(t, 0.0, 1.0))
    r = int(255 * t)
    b = int(255 * (1.0 - t))
    g = int(80 + 120 * (1 - abs(t - 0.5) * 2))
    return f"#{r:02x}{g:02x}{b:02x}"


if __name__ == "__main__":
    main()
