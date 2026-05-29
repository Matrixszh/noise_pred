from __future__ import annotations

from pathlib import Path

import pandas as pd

from noisepred.config import ProjectPaths, default_paths
from noisepred.io_utils import ensure_dir, write_parquet
from noisepred.modeling import load_model, predict


def generate_predictions_report(
    dataset_df: pd.DataFrame,
    *,
    model_path: Path,
    paths: ProjectPaths | None = None,
    out_name: str = "predictions.parquet",
) -> Path:
    paths = paths or default_paths()
    ensure_dir(paths.reports_dir)
    bundle = load_model(model_path)
    preds = predict(bundle, dataset_df)
    out = dataset_df.copy()
    out["pred_noise_db"] = preds
    report_path = paths.reports_dir / out_name
    write_parquet(out, report_path)
    return report_path
