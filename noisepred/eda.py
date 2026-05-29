from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

from noisepred.config import ProjectPaths, default_paths
from noisepred.io_utils import ensure_dir


def save_noise_distribution(df: pd.DataFrame, *, value_col: str = "noise_db", paths: ProjectPaths | None = None) -> Path:
    paths = paths or default_paths()
    ensure_dir(paths.figures_dir)
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = pd.to_numeric(df[value_col], errors="coerce").dropna().to_numpy()
    ax.hist(vals, bins=40, color="#4C78A8", alpha=0.9)
    ax.set_title("Noise distribution")
    ax.set_xlabel("dB")
    ax.set_ylabel("Count")
    out = paths.figures_dir / "noise_distribution.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_daily_weekly_patterns(
    df: pd.DataFrame,
    *,
    value_col: str = "noise_db",
    hour_col: str = "hour",
    dow_col: str = "day_of_week",
    paths: ProjectPaths | None = None,
) -> tuple[Path, Path]:
    paths = paths or default_paths()
    ensure_dir(paths.figures_dir)
    d1 = df.groupby(hour_col)[value_col].mean(numeric_only=True).reindex(range(24))
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(d1.index, d1.values, color="#F58518")
    ax1.set_title("Average noise by hour")
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("dB")
    out1 = paths.figures_dir / "avg_noise_by_hour.png"
    fig1.tight_layout()
    fig1.savefig(out1, dpi=150)
    plt.close(fig1)

    d2 = df.groupby(dow_col)[value_col].mean(numeric_only=True).reindex(range(7))
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.bar(d2.index, d2.values, color="#54A24B")
    ax2.set_title("Average noise by day-of-week")
    ax2.set_xlabel("Day of week (Mon=0)")
    ax2.set_ylabel("dB")
    out2 = paths.figures_dir / "avg_noise_by_dow.png"
    fig2.tight_layout()
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)
    return out1, out2


def save_correlation_matrix(
    df: pd.DataFrame,
    *,
    paths: ProjectPaths | None = None,
    out_name: str = "correlation_matrix.html",
) -> Path:
    paths = paths or default_paths()
    ensure_dir(paths.figures_dir)
    numeric = df.select_dtypes(include=[np.number]).copy()
    corr = numeric.corr(numeric_only=True)
    fig = px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, title="Correlation matrix")
    out = paths.figures_dir / out_name
    fig.write_html(out)
    return out
