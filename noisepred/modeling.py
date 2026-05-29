from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from noisepred.config import ProjectPaths, default_paths
from noisepred.io_utils import ensure_dir, write_json

try:
    from xgboost import XGBRegressor
except Exception:  # noqa: BLE001
    XGBRegressor = None


@dataclass(frozen=True)
class TrainResult:
    model_name: str
    metrics: dict[str, float]
    model_path: Path


def _split_time(df: pd.DataFrame, *, timestamp_col: str = "timestamp_utc", test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values(timestamp_col)
    n_test = max(1, int(len(ordered) * test_frac))
    split_idx = max(1, len(ordered) - n_test)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def _build_preprocessor(df: pd.DataFrame, *, target_col: str) -> tuple[ColumnTransformer, list[str]]:
    features = [c for c in df.columns if c not in {target_col, "geometry"}]
    X = df[features]
    numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in features if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return pre, features


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _make_model(name: Literal["linear", "rf", "xgb"]) -> Any:
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    if name == "xgb":
        if XGBRegressor is None:
            raise RuntimeError("xgboost is not available. Install xgboost to use the XGBoost model.")
        return XGBRegressor(
            n_estimators=800,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model name: {name}")


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    target_col: str = "noise_db",
    timestamp_col: str = "timestamp_utc",
    test_frac: float = 0.2,
    models: tuple[Literal["linear", "rf", "xgb"], ...] = ("linear", "rf", "xgb"),
    paths: ProjectPaths | None = None,
) -> list[TrainResult]:
    paths = paths or default_paths()
    ensure_dir(paths.models_dir)
    ensure_dir(paths.reports_dir)

    data = df.dropna(subset=[target_col]).copy()
    train_df, test_df = _split_time(data, timestamp_col=timestamp_col, test_frac=test_frac)
    pre, features = _build_preprocessor(train_df, target_col=target_col)

    X_train = train_df[features]
    y_train = pd.to_numeric(train_df[target_col], errors="coerce").to_numpy()
    X_test = test_df[features]
    y_test = pd.to_numeric(test_df[target_col], errors="coerce").to_numpy()

    results: list[TrainResult] = []
    for name in models:
        estimator = _make_model(name)
        pipe = Pipeline([("pre", pre), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        m = _metrics(y_test, preds)
        model_path = paths.models_dir / f"{name}_model.joblib"
        joblib.dump(
            {
                "model_name": name,
                "pipeline": pipe,
                "features": features,
                "target_col": target_col,
                "timestamp_col": timestamp_col,
            },
            model_path,
        )
        results.append(TrainResult(model_name=name, metrics=m, model_path=model_path))

    report = {
        "target_col": target_col,
        "timestamp_col": timestamp_col,
        "test_frac": test_frac,
        "results": [
            {"model": r.model_name, "metrics": r.metrics, "model_path": str(r.model_path)} for r in results
        ],
    }
    write_json(report, paths.reports_dir / "training_report.json")
    return results


def load_model(model_path: Path) -> dict[str, Any]:
    return joblib.load(model_path)


def predict(
    model_bundle: dict[str, Any],
    df: pd.DataFrame,
) -> np.ndarray:
    pipe = model_bundle["pipeline"]
    features = model_bundle["features"]
    X = df[features].copy()
    return pipe.predict(X)
