"""Shared evaluation metrics, ground-truth eligibility, and Duan smearing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def forward_log_transform(y: np.ndarray | pd.Series, *, offset: float = 1.0) -> np.ndarray:
    """Apply log(y + offset) transformation."""
    arr = np.asarray(y, dtype=np.float64)
    shifted = arr + float(offset)
    if (shifted <= 0).any():
        raise ValueError("Cannot log-transform values where y + offset <= 0.")
    return np.log(shifted)


def fit_duan_smearing_factor(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Fit Duan's smearing factor mean(exp(z - z_hat)) on training residuals only."""
    residuals = np.asarray(y_true_log, dtype=np.float64) - np.asarray(y_pred_log, dtype=np.float64)
    return float(np.mean(np.exp(residuals)))


def inverse_log_duan(
    y_pred_log: np.ndarray | pd.Series,
    *,
    smearing_factor: float,
    offset: float = 1.0,
) -> np.ndarray:
    """Invert log(y + offset) predictions back to original PM2.5 scale with Duan smearing."""
    arr = np.asarray(y_pred_log, dtype=np.float64)
    return np.exp(arr) * float(smearing_factor) - float(offset)


def align_and_filter_predictions(
    predictions: pd.DataFrame,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align predictions by (sensor_id, target_timestamp) and filter to genuinely observed targets."""
    preds = predictions.copy(deep=True)
    preds["sensor_id"] = preds["sensor_id"].astype("string")
    preds["target_timestamp"] = pd.to_datetime(preds["target_timestamp"], utc=True)

    truth = raw_df[["sensor_id", "timestamp", "pm25", "pm25_observed"]].copy()
    truth["sensor_id"] = truth["sensor_id"].astype("string")
    truth["timestamp"] = pd.to_datetime(truth["timestamp"], utc=True)
    truth = truth.rename(
        columns={
            "timestamp": "target_timestamp",
            "pm25": "raw_pm25",
            "pm25_observed": "raw_pm25_observed",
        }
    )

    merged = preds.merge(truth, on=["sensor_id", "target_timestamp"], how="inner")
    eligible = merged[merged["raw_pm25_observed"] & merged["raw_pm25"].notna()].copy()
    eligible["y_true"] = eligible["raw_pm25"].astype("float64")
    return eligible


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float | int]:
    """Compute MAE, RMSE, R2, and sample count on original PM2.5 scale."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid]
    yp = yp[valid]
    n = int(len(yt))
    if n == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "n_samples": 0}

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "n_samples": n}


def evaluate_predictions(
    predictions: pd.DataFrame,
    config: dict[str, Any],
    *,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Evaluate predictions grouped by model, imputation, availability, run_seed, and split."""
    if raw_df is not None:
        eval_df = align_and_filter_predictions(predictions, raw_df)
    else:
        eval_df = predictions.copy(deep=True)
        if "pm25_observed" in eval_df.columns:
            eval_df = eval_df[eval_df["pm25_observed"].astype(bool)].copy()

    group_cols = ["model", "imputation", "availability", "run_seed", "split"]
    rows: list[dict[str, Any]] = []
    for keys, grp in eval_df.groupby(group_cols, sort=False, dropna=False):
        stats = compute_metrics(grp["y_true"], grp["y_pred"])
        rows.append(
            {
                "model": keys[0],
                "imputation": keys[1],
                "availability": float(keys[2]),
                "run_seed": int(keys[3]),
                "split": keys[4],
                **stats,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["model", "imputation", "availability", "run_seed", "split", "MAE", "RMSE", "R2", "n_samples"],
    )
