from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_to_file(url: str, out_path: Path, *, timeout_s: int = 60) -> Path:
    ensure_dir(out_path.parent)
    with requests.get(url, stream=True, timeout=timeout_s) as r:
        r.raise_for_status()
        out_path.write_bytes(r.content)
    return out_path


def read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv"}:
        return pd.read_csv(path)
    if suffix in {".parquet"}:
        return pd.read_parquet(path)
    if suffix in {".json"}:
        return pd.read_json(path)
    raise ValueError(f"Unsupported file type: {suffix} for {path}")


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)
    return path


def write_json(obj: Any, path: Path) -> Path:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    return value
