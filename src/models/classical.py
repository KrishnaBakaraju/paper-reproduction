"""Member 3: Traditional ML models (Random Forest and XGBoost).

Follows docs/SHARED_EXPERIMENTAL_PROTOCOL.md and uses shared utilities from
src.experiments.protocol and src.evaluation.metrics without duplication.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit

from src.common.seeds import set_global_seed
from src.evaluation.metrics import (
    evaluate_predictions,
    fit_duan_smearing_factor,
    forward_log_transform,
    inverse_log_duan,
)
from src.experiments.protocol import (
    PREDICTION_COLUMNS,
    build_ml_features,
    run_leakage_safe_imputation,
    split_chronological,
)
from src.missingness.masks import apply_missing_mask


def _get_cv_splitter(config: dict[str, Any] | None) -> Any:
    proto = (config or {}).get("protocol", {})
    split_cfg = proto.get("split", {})
    n_splits = int(split_cfg.get("cv_folds", 5))
    strategy = str(split_cfg.get("strategy", "chronological"))
    seed = int((config or {}).get("project", {}).get("seed", 42))
    if strategy == "chronological":
        return TimeSeriesSplit(n_splits=n_splits)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _grid_size(param_grid: dict[str, list[Any]]) -> int:
    size = 1
    for vals in param_grid.values():
        size *= max(1, len(vals))
    return size


def train_rf(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    config: dict[str, Any],
) -> tuple[RandomForestRegressor, dict[str, Any]]:
    """Train Random Forest with paper hyperparameter grid and 5-fold CV."""
    seed = int(config.get("project", {}).get("seed", 42))
    set_global_seed(seed)

    rf_cfg = config.get("models", {}).get("rf", {})
    param_grid = dict(
        rf_cfg.get(
            "param_grid",
            {
                "n_estimators": [50, 100, 200, 300, 500, 800, 1000, 2000],
                "max_depth": [5, 10, 20, 30, 40, None],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 4, 8, 10],
            },
        )
    )
    search_mode = str(rf_cfg.get("search_mode", "exhaustive"))
    n_jobs = int(rf_cfg.get("n_jobs", -1))
    cv = _get_cv_splitter(config)

    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    t0 = time.perf_counter()

    if search_mode == "exhaustive" or _grid_size(param_grid) <= 24:
        base = RandomForestRegressor(random_state=seed, n_jobs=n_jobs)
        search = GridSearchCV(
            estimator=base,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_arr, y_arr)
        best_estimator = search.best_estimator_
        best_params = dict(search.best_params_)
        best_cv_rmse = float(-search.best_score_)
        n_evaluated = _grid_size(param_grid)
    elif search_mode == "staged":
        candidates = _staged_xgb_candidates(param_grid, max_stage1=int(rf_cfg.get("max_staged_candidates", 12)))
        best_params = candidates[0]
        best_cv_rmse = float("inf")
        for params in candidates:
            fold_rmses: list[float] = []
            for tr_idx, va_idx in cv.split(X_arr):
                est = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
                est.fit(X_arr[tr_idx], y_arr[tr_idx])
                preds = est.predict(X_arr[va_idx])
                fold_rmses.append(float(np.sqrt(np.mean((preds - y_arr[va_idx]) ** 2))))
            mean_rmse = float(np.mean(fold_rmses))
            if mean_rmse < best_cv_rmse:
                best_cv_rmse = mean_rmse
                best_params = dict(params)
        best_estimator = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **best_params)
        best_estimator.fit(X_arr, y_arr)
        n_evaluated = len(candidates)
    else:
        raise ValueError(f"Unsupported rf search_mode={search_mode!r}.")

    elapsed = time.perf_counter() - t0
    meta = {
        "model": "rf",
        "search_mode": search_mode,
        "best_params": best_params,
        "best_cv_rmse": best_cv_rmse,
        "grid_candidates": _grid_size(param_grid),
        "candidates_evaluated": n_evaluated,
        "train_seconds": round(elapsed, 3),
        "seed": seed,
    }
    return best_estimator, meta


def _staged_xgb_candidates(param_grid: dict[str, list[Any]], max_stage1: int = 24) -> list[dict[str, Any]]:
    """Deterministic coarse-to-fine subset of the exact paper XGBoost grid."""
    keys = list(param_grid.keys())
    all_combos = list(itertools.product(*(param_grid[k] for k in keys)))
    if len(all_combos) <= max_stage1:
        return [dict(zip(keys, c)) for c in all_combos]
    step = max(1, len(all_combos) // max_stage1)
    sampled = all_combos[::step][:max_stage1]
    return [dict(zip(keys, c)) for c in sampled]


def train_xgboost(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Train XGBoost with paper hyperparameter grid, CV, and early stopping."""
    from xgboost import XGBRegressor

    seed = int(config.get("project", {}).get("seed", 42))
    set_global_seed(seed)

    xgb_cfg = config.get("models", {}).get("xgboost", {})
    param_grid = dict(
        xgb_cfg.get(
            "param_grid",
            {
                "n_estimators": [50, 100, 200, 300, 500, 800, 1000, 2000],
                "learning_rate": [0.001, 0.005, 0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 6, 9, 12],
                "subsample": [0.6, 0.7, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
                "gamma": [0, 0.1, 0.25, 0.5],
                "reg_lambda": [1, 10, 20, 50, 100],
            },
        )
    )
    search_mode = str(xgb_cfg.get("search_mode", "staged"))
    early_stopping_rounds = xgb_cfg.get("early_stopping_rounds", 20)
    tree_method = str(xgb_cfg.get("tree_method", "hist"))
    cv = _get_cv_splitter(config)

    t0 = time.perf_counter()
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)

    if search_mode == "exhaustive" or _grid_size(param_grid) <= 32:
        base = XGBRegressor(
            random_state=seed,
            tree_method=tree_method,
            n_jobs=-1,
        )
        search = GridSearchCV(
            estimator=base,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
            refit=False,
        )
        search.fit(X_arr, y_arr)
        best_params = dict(search.best_params_)
        best_cv_rmse = float(-search.best_score_)
        n_evaluated = _grid_size(param_grid)
    elif search_mode == "staged":
        candidates = _staged_xgb_candidates(param_grid, max_stage1=int(xgb_cfg.get("max_staged_candidates", 24)))
        best_params = candidates[0]
        best_cv_rmse = float("inf")
        for params in candidates:
            fold_rmses: list[float] = []
            for tr_idx, va_idx in cv.split(X_arr):
                est = XGBRegressor(
                    random_state=seed,
                    tree_method=tree_method,
                    n_jobs=-1,
                    early_stopping_rounds=early_stopping_rounds,
                    eval_metric="rmse",
                    **params,
                )
                est.fit(
                    X_arr[tr_idx],
                    y_arr[tr_idx],
                    eval_set=[(X_arr[va_idx], y_arr[va_idx])],
                    verbose=False,
                )
                preds = est.predict(X_arr[va_idx])
                fold_rmses.append(float(np.sqrt(np.mean((preds - y_arr[va_idx]) ** 2))))
            mean_rmse = float(np.mean(fold_rmses))
            if mean_rmse < best_cv_rmse:
                best_cv_rmse = mean_rmse
                best_params = dict(params)
        n_evaluated = len(candidates)
    else:
        raise ValueError(f"Unsupported xgboost search_mode={search_mode!r}.")

    # Final refit with early stopping on a trailing 10% chronological validation slice
    n_total = len(X_arr)
    val_cut = max(1, int(np.floor(n_total * 0.9)))
    if val_cut < n_total and early_stopping_rounds is not None:
        final_model = XGBRegressor(
            random_state=seed,
            tree_method=tree_method,
            n_jobs=-1,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="rmse",
            **best_params,
        )
        final_model.fit(
            X_arr[:val_cut],
            y_arr[:val_cut],
            eval_set=[(X_arr[val_cut:], y_arr[val_cut:])],
            verbose=False,
        )
    else:
        final_model = XGBRegressor(
            random_state=seed,
            tree_method=tree_method,
            n_jobs=-1,
            **best_params,
        )
        final_model.fit(X_arr, y_arr, verbose=False)

    elapsed = time.perf_counter() - t0
    meta = {
        "model": "xgboost",
        "search_mode": search_mode,
        "best_params": best_params,
        "best_cv_rmse": best_cv_rmse,
        "grid_candidates_total": _grid_size(param_grid),
        "candidates_evaluated": n_evaluated,
        "early_stopping_rounds": early_stopping_rounds,
        "train_seconds": round(elapsed, 3),
        "seed": seed,
    }
    return final_model, meta


def predict_model(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Predict PM2.5 using a fitted estimator (or (estimator, meta) tuple)."""
    estimator = model[0] if isinstance(model, tuple) else model
    X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
    if len(X_arr) == 0:
        return np.empty((0,), dtype=np.float64)
    return np.asarray(estimator.predict(X_arr), dtype=np.float64)


def run_classical_condition(
    raw_df: pd.DataFrame,
    mask: pd.DataFrame,
    *,
    model_name: str,
    imputation_method: str,
    availability: float,
    config: dict[str, Any],
    seed: int = 42,
    split_series: pd.Series | None = None,
    scale: str = "original",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run one (model, imputation, availability, scale) condition under the shared protocol."""
    if model_name not in ("rf", "xgboost"):
        raise ValueError(f"Unsupported classical model={model_name!r}; expected 'rf' or 'xgboost'.")

    cfg = {**config, "project": {**config.get("project", {}), "seed": int(seed)}}
    splits = split_series if split_series is not None else split_chronological(raw_df, cfg)
    masked_df = apply_missing_mask(raw_df, mask)
    imputed_df = run_leakage_safe_imputation(
        masked_df, imputation_method, cfg, split_series=splits
    )

    X_all, y_all, meta_all = build_ml_features(
        imputed_df,
        cfg,
        split_series=splits,
        raw_observed_series=raw_df["pm25_observed"],
        return_meta=True,
    )
    train_mask = meta_all["split"].isin(["train", "validation"]).to_numpy()
    test_mask = (meta_all["split"] == "test").to_numpy()

    X_train = X_all.loc[train_mask].reset_index(drop=True)
    y_train_orig = y_all.loc[train_mask].to_numpy(dtype=np.float64)
    X_test = X_all.loc[test_mask].reset_index(drop=True)
    meta_test = meta_all.loc[test_mask].reset_index(drop=True)

    if len(X_train) < 5 or len(X_test) == 0:
        empty_preds = pd.DataFrame(columns=list(PREDICTION_COLUMNS))
        empty_metrics = pd.DataFrame(
            [
                {
                    "model": model_name,
                    "imputation": imputation_method,
                    "availability": float(availability),
                    "run_seed": int(seed),
                    "split": "test",
                    "MAE": float("nan"),
                    "RMSE": float("nan"),
                    "R2": float("nan"),
                    "n_samples": 0,
                }
            ]
        )
        return empty_preds, empty_metrics, {
            "model": model_name,
            "empty_windows": True,
            "n_train_windows": int(len(X_train)),
            "n_test_windows": int(len(X_test)),
        }

    offset = float(cfg.get("protocol", {}).get("target_transform", {}).get("log_offset", 1.0))
    if scale == "log_duan":
        y_train_fit = forward_log_transform(y_train_orig, offset=offset)
    elif scale == "original":
        y_train_fit = y_train_orig
    else:
        raise ValueError(f"Unsupported scale={scale!r}; expected 'original' or 'log_duan'.")

    trainer = train_rf if model_name == "rf" else train_xgboost
    estimator, train_meta = trainer(X_train, y_train_fit, cfg)

    y_pred_raw = predict_model(estimator, X_test)
    if scale == "log_duan":
        y_train_pred_log = predict_model(estimator, X_train)
        smear = fit_duan_smearing_factor(y_train_fit, y_train_pred_log)
        y_pred = inverse_log_duan(y_pred_raw, smearing_factor=smear, offset=offset)
        train_meta["duan_smearing_factor"] = smear
    else:
        y_pred = y_pred_raw

    preds_df = pd.DataFrame(
        {
            "timestamp": meta_test["timestamp"],
            "target_timestamp": meta_test["target_timestamp"],
            "sensor_id": meta_test["sensor_id"],
            "y_true": y_all.loc[test_mask].to_numpy(dtype=np.float64),
            "y_pred": y_pred,
            "model": model_name,
            "imputation": imputation_method,
            "availability": float(availability),
            "run_seed": int(seed),
            "split": "test",
            "scale": "original",
        },
        columns=list(PREDICTION_COLUMNS),
    )
    metrics_df = evaluate_predictions(preds_df, cfg, raw_df=raw_df)
    return preds_df, metrics_df, train_meta
