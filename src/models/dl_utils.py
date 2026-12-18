"""Shared PyTorch training, scaling, prediction, and evaluation helpers (Member 4)."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.seeds import set_global_seed
from src.evaluation.metrics import (
    evaluate_predictions,
    fit_duan_smearing_factor,
    forward_log_transform,
    inverse_log_duan,
)
from src.experiments.protocol import (
    PREDICTION_COLUMNS,
    build_sequences,
    run_leakage_safe_imputation,
    split_chronological,
)
from src.missingness.masks import apply_missing_mask


def resolve_device(config: dict[str, Any] | None = None) -> torch.device:
    """Select CUDA GPU if available unless explicitly forced to CPU."""
    force_cpu = bool((config or {}).get("models", {}).get("force_cpu", False))
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fit_sequence_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature mean and std on training windows ONLY."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_sequences(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize 3D sequence tensor using training-fit mean and std."""
    return ((X - mean) / std).astype(np.float32)


def train_pytorch_regressor(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int = 42,
    l2_fn: Callable[[nn.Module], torch.Tensor] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch regression model with Adam, MSE loss, and early stopping."""
    set_global_seed(seed)
    device = resolve_device(config)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    criterion = nn.MSELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(-1)
    n_train = int(X_train_t.shape[0])
    bs = int(batch_size)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(-1)

    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        train_losses: list[float] = []
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            if l2_fn is not None:
                loss = loss + l2_fn(model)
            batch_loss = float(loss.item())
            if not math.isfinite(batch_loss):
                raise ValueError(
                    f"Non-finite training loss ({batch_loss}) detected at epoch {epoch}."
                )
            loss.backward()
            optimizer.step()
            train_losses.append(batch_loss)

        if not train_losses:
            raise ValueError(
                f"Non-finite training loss (no training batches, n_train={n_train}) at epoch {epoch}."
            )
        train_loss = float(np.mean(train_losses))
        if not math.isfinite(train_loss):
            raise ValueError(
                f"Non-finite training loss ({train_loss}) detected at epoch {epoch}."
            )

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = float(criterion(val_preds, y_val_t).item())

        if not math.isfinite(val_loss):
            raise ValueError(
                f"Non-finite validation loss ({val_loss}) detected at epoch {epoch}."
            )

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if math.isfinite(val_loss) and val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= int(patience):
                break

    if best_state is None or not math.isfinite(best_val_loss):
        raise ValueError(
            "Training finished without obtaining a valid checkpoint with finite validation loss."
        )

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    return model, {
        "device": str(device),
        "epochs_ran": len(history),
        "best_val_mse": best_val_loss,
        "train_seconds": round(elapsed, 3),
        "history": history,
    }


def predict_dl_model(model: nn.Module, X: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
    """Run batched inference on a PyTorch sequence model."""
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), int(batch_size)):
            xb = torch.tensor(X[start : start + int(batch_size)], dtype=torch.float32, device=device)
            out = model(xb).squeeze(-1).detach().cpu().numpy()
            preds.append(np.atleast_1d(out))
    result = np.concatenate(preds, axis=0).astype(np.float64)
    if not np.all(np.isfinite(result)):
        n_bad = int(np.sum(~np.isfinite(result)))
        raise ValueError(
            f"Non-finite values (NaN or Inf) detected in model predictions ({n_bad}/{len(result)} predictions)."
        )
    return result


def run_dl_condition(
    raw_df: pd.DataFrame,
    mask: pd.DataFrame,
    *,
    model_name: str,
    build_fn: Callable[[tuple[int, int], dict[str, Any]], nn.Module],
    imputation_method: str,
    availability: float,
    config: dict[str, Any],
    seed: int = 42,
    split_series: pd.Series | None = None,
    scale: str = "original",
    l2_fn: Callable[[nn.Module], torch.Tensor] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run one deep-learning condition end-to-end under the shared experimental protocol."""
    set_global_seed(seed)
    cfg = {**config, "project": {**config.get("project", {}), "seed": int(seed)}}
    splits = split_series if split_series is not None else split_chronological(raw_df, cfg)
    masked_df = apply_missing_mask(raw_df, mask)
    imputed_df = run_leakage_safe_imputation(
        masked_df, imputation_method, cfg, split_series=splits
    )

    lookback = int(cfg.get("protocol", {}).get("forecast", {}).get("lookback_hours", 24))
    horizon = int(cfg.get("protocol", {}).get("forecast", {}).get("horizon_hours", 1))
    X_all, y_all, meta_all = build_sequences(
        imputed_df,
        lookback=lookback,
        horizon=horizon,
        config=cfg,
        split_series=splits,
        raw_observed_series=raw_df["pm25_observed"],
    )

    tr_idx = (meta_all["split"] == "train").to_numpy()
    va_idx = (meta_all["split"] == "validation").to_numpy()
    te_idx = (meta_all["split"] == "test").to_numpy()

    if int(tr_idx.sum()) < 2 or int(va_idx.sum()) == 0 or int(te_idx.sum()) == 0:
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
            "n_train_windows": int(tr_idx.sum()),
            "n_val_windows": int(va_idx.sum()),
            "n_test_windows": int(te_idx.sum()),
            "seed": int(seed),
        }

    mean, std = fit_sequence_scaler(X_all[tr_idx])
    X_train = transform_sequences(X_all[tr_idx], mean, std)
    X_val = transform_sequences(X_all[va_idx], mean, std)
    X_test = transform_sequences(X_all[te_idx], mean, std)

    y_train_orig = y_all[tr_idx]
    y_val_orig = y_all[va_idx]
    y_test_orig = y_all[te_idx]
    meta_test = meta_all.loc[te_idx].reset_index(drop=True)

    offset = float(cfg.get("protocol", {}).get("target_transform", {}).get("log_offset", 1.0))
    if scale == "log_duan":
        y_train_fit = forward_log_transform(y_train_orig, offset=offset)
        y_val_fit = forward_log_transform(y_val_orig, offset=offset)
    elif scale == "original":
        y_train_fit = y_train_orig
        y_val_fit = y_val_orig
    else:
        raise ValueError(f"Unsupported scale={scale!r}; expected 'original' or 'log_duan'.")

    model_cfg = cfg.get("models", {}).get(model_name, {})
    model = build_fn((lookback, X_all.shape[2]), cfg)
    trained_model, train_meta = train_pytorch_regressor(
        model,
        X_train,
        y_train_fit,
        X_val,
        y_val_fit,
        learning_rate=float(model_cfg.get("learning_rate", 1e-3)),
        batch_size=int(model_cfg.get("batch_size", 16)),
        max_epochs=int(model_cfg.get("max_epochs", 200)),
        patience=int(model_cfg.get("early_stopping_patience", 10)),
        seed=seed,
        l2_fn=l2_fn,
        config=cfg,
    )

    y_pred_raw = predict_dl_model(trained_model, X_test)
    if scale == "log_duan":
        y_train_pred_log = predict_dl_model(trained_model, X_train)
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
            "y_true": y_test_orig,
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
    train_meta["model"] = model_name
    train_meta["seed"] = int(seed)
    return preds_df, metrics_df, train_meta
