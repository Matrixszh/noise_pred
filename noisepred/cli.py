from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

from noisepred.config import default_paths
from noisepred.eda import save_correlation_matrix, save_daily_weekly_patterns, save_noise_distribution
from noisepred.ingestion import fetch_openweather_forecast, fetch_osm_landuse, fetch_osm_roads
from noisepred.inference import generate_predictions_report
from noisepred.modeling import train_and_evaluate
from noisepred.preprocessing import build_unified_dataset


def load_unified(path: Path) -> gpd.GeoDataFrame:
    df = pd.read_parquet(path)
    geom = gpd.GeoSeries.from_wkb(df["geometry"], crs="EPSG:4326")
    df = df.drop(columns=["geometry"])
    return gpd.GeoDataFrame(df, geometry=geom)


def cmd_ingest_osm(_: argparse.Namespace) -> None:
    paths = default_paths()
    fetch_osm_roads(paths=paths)
    fetch_osm_landuse(paths=paths)


def cmd_ingest_weather(args: argparse.Namespace) -> None:
    fetch_openweather_forecast(lat=args.lat, lon=args.lon, units=args.units)


def cmd_build_dataset(args: argparse.Namespace) -> None:
    paths = default_paths()
    noise = Path(args.noise_file)
    weather = Path(args.weather_file) if args.weather_file else None
    build_unified_dataset(
        noise,
        weather_file=weather,
        include_osm=not args.no_osm,
        paths=paths,
        out_name=args.out_name,
    )


def cmd_train(args: argparse.Namespace) -> None:
    paths = default_paths()
    gdf = load_unified(paths.data_processed / args.dataset_name)
    df = gdf.drop(columns=["geometry"])
    train_and_evaluate(
        df,
        target_col=args.target_col,
        timestamp_col=args.timestamp_col,
        test_frac=args.test_frac,
        models=tuple(args.models),
        paths=paths,
    )


def cmd_eda(args: argparse.Namespace) -> None:
    paths = default_paths()
    gdf = load_unified(paths.data_processed / args.dataset_name)
    df = gdf.drop(columns=["geometry"])
    save_noise_distribution(df, value_col=args.target_col, paths=paths)
    save_daily_weekly_patterns(df, value_col=args.target_col, paths=paths)
    save_correlation_matrix(df, paths=paths)


def cmd_predict(args: argparse.Namespace) -> None:
    paths = default_paths()
    gdf = load_unified(paths.data_processed / args.dataset_name)
    df = gdf.drop(columns=["geometry"]).copy()
    generate_predictions_report(
        df,
        model_path=Path(args.model_path),
        paths=paths,
        out_name=args.out_name,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="noisepred", description="Urban Noise Prediction pipeline utilities")
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("ingest-osm", help="Fetch OSM roads and landuse context for London")
    s1.set_defaults(func=cmd_ingest_osm)

    s2 = sub.add_parser("ingest-weather", help="Fetch OpenWeatherMap forecast (5-day/3-hour)")
    s2.add_argument("--lat", type=float, default=51.5072)
    s2.add_argument("--lon", type=float, default=-0.1276)
    s2.add_argument("--units", type=str, choices=["metric", "imperial", "standard"], default="metric")
    s2.set_defaults(func=cmd_ingest_weather)

    s3 = sub.add_parser("build-dataset", help="Build unified spatio-temporal dataset from a noise CSV/JSON/Parquet")
    s3.add_argument("noise_file", type=str)
    s3.add_argument("--weather-file", type=str, default=None)
    s3.add_argument("--no-osm", action="store_true")
    s3.add_argument("--out-name", type=str, default="unified_noise_dataset.parquet")
    s3.set_defaults(func=cmd_build_dataset)

    s4 = sub.add_parser("train", help="Train models and write a training report")
    s4.add_argument("--dataset-name", type=str, default="unified_noise_dataset.parquet")
    s4.add_argument("--target-col", type=str, default="noise_db")
    s4.add_argument("--timestamp-col", type=str, default="timestamp_utc")
    s4.add_argument("--test-frac", type=float, default=0.2)
    s4.add_argument("--models", nargs="+", default=["linear", "rf", "xgb"], choices=["linear", "rf", "xgb"])
    s4.set_defaults(func=cmd_train)

    s5 = sub.add_parser("eda", help="Generate core EDA plots into artifacts/figures")
    s5.add_argument("--dataset-name", type=str, default="unified_noise_dataset.parquet")
    s5.add_argument("--target-col", type=str, default="noise_db")
    s5.set_defaults(func=cmd_eda)

    s6 = sub.add_parser("predict", help="Generate a prediction report using a trained model bundle")
    s6.add_argument("--dataset-name", type=str, default="unified_noise_dataset.parquet")
    s6.add_argument("--model-path", type=str, required=True)
    s6.add_argument("--out-name", type=str, default="predictions.parquet")
    s6.set_defaults(func=cmd_predict)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
