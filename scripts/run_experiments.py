"""Resumable experiment matrix runner for Members 3 and 4 (Stage 2)."""

from __future__ import annotations

import argparse
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_project_root, load_config
from src.common.logging import get_logger, save_run_log
from src.common.schema import load_processed_data
from src.data.canonicalize import load_canonical_research_dataset
from src.experiments.protocol import (
    make_run_id,
    save_predictions,
    split_chronological,
    upsert_metrics_row,
)
from src.missingness.masks import generate_missing_mask
from src.models.classical import run_classical_condition
from src.models.cnn import build_cnn
from src.models.dl_utils import run_dl_condition
from src.models.lstm import build_lstm
from src.models.lstm_attention import build_lstm_attention


ALL_MODELS: tuple[str, ...] = ("rf", "xgboost", "cnn", "lstm", "lstm_am")
ALL_IMPUTATIONS: tuple[str, ...] = ("none", "kriging", "mean", "knn")
ALL_AVAILABILITIES: tuple[float, ...] = (0.9, 0.6, 0.3)

logger = get_logger("run_experiments")


def _software_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "torch"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _is_completed(run_id: str, pred_path: Path, log_path: Path) -> bool:
    if not (pred_path.exists() and log_path.exists()):
        return False
    try:
        import json

        payload = json.loads(log_path.read_text(encoding="utf-8"))
        return payload.get("status") == "completed"
    except Exception:
        return False


def execute_single_run(
    raw_df: pd.DataFrame,
    mask: pd.DataFrame,
    *,
    model_name: str,
    imputation_method: str,
    availability: float,
    scale: str,
    seed: int,
    config: dict[str, Any],
    splits: pd.Series,
    outputs_root: Path,
    overwrite: bool = False,
    execution_mode: str = "standard",
) -> dict[str, Any]:
    """Execute or resume a single (model, imputation, availability, scale, seed) run."""
    run_id = make_run_id(
        model=model_name,
        imputation=imputation_method,
        availability=availability,
        scale=scale,
        seed=seed,
    )
    pred_path = outputs_root / "predictions" / f"{run_id}.csv"
    log_path = outputs_root / "logs" / f"{run_id}.json"
    metrics_csv = outputs_root / "metrics" / "experiment_metrics.csv"

    if not overwrite and _is_completed(run_id, pred_path, log_path):
        logger.info("Skipping completed run: %s", run_id)
        return {"run_id": run_id, "status": "skipped_completed"}

    try:
        if model_name in ("rf", "xgboost"):
            preds_df, metrics_df, train_meta = run_classical_condition(
                raw_df,
                mask,
                model_name=model_name,
                imputation_method=imputation_method,
                availability=availability,
                config=config,
                seed=seed,
                split_series=splits,
                scale=scale,
            )
        elif model_name == "cnn":
            preds_df, metrics_df, train_meta = run_dl_condition(
                raw_df,
                mask,
                model_name="cnn",
                build_fn=build_cnn,
                imputation_method=imputation_method,
                availability=availability,
                config=config,
                seed=seed,
                split_series=splits,
                scale=scale,
            )
        elif model_name == "lstm":
            preds_df, metrics_df, train_meta = run_dl_condition(
                raw_df,
                mask,
                model_name="lstm",
                build_fn=build_lstm,
                imputation_method=imputation_method,
                availability=availability,
                config=config,
                seed=seed,
                split_series=splits,
                scale=scale,
                l2_fn=lambda m: m.l2_penalty(),
            )
        elif model_name == "lstm_am":
            preds_df, metrics_df, train_meta = run_dl_condition(
                raw_df,
                mask,
                model_name="lstm_am",
                build_fn=build_lstm_attention,
                imputation_method=imputation_method,
                availability=availability,
                config=config,
                seed=seed,
                split_series=splits,
                scale=scale,
            )
        else:
            raise ValueError(f"Unsupported model_name={model_name!r}")

        save_predictions(preds_df, pred_path)
        metric_row = metrics_df.iloc[0].to_dict() if not metrics_df.empty else {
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
        metric_row["run_id"] = run_id
        metric_row["scale"] = scale
        metric_row["execution_mode"] = execution_mode
        upsert_metrics_row(metric_row, metrics_csv)

        # Strip per-epoch history if large; keep summary
        log_meta = {k: v for k, v in train_meta.items() if k != "history"}
        save_run_log(
            log_path,
            {
                "run_id": run_id,
                "status": "completed",
                "execution_mode": execution_mode,
                "model": model_name,
                "imputation": imputation_method,
                "availability": float(availability),
                "scale": scale,
                "seed": int(seed),
                "n_predictions": int(len(preds_df)),
                "metrics": metric_row,
                "train_meta": log_meta,
                "software_versions": _software_versions(),
                "predictions_path": str(pred_path),
            },
        )
        logger.info("Completed %s | RMSE=%.4f n=%s", run_id, metric_row["RMSE"], metric_row["n_samples"])
        return {"run_id": run_id, "status": "completed", "metrics": metric_row}
    except Exception as exc:
        save_run_log(
            log_path,
            {
                "run_id": run_id,
                "status": "failed",
                "execution_mode": execution_mode,
                "model": model_name,
                "imputation": imputation_method,
                "availability": float(availability),
                "scale": scale,
                "seed": int(seed),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "software_versions": _software_versions(),
            },
        )
        logger.error("Failed %s: %s", run_id, exc)
        return {"run_id": run_id, "status": "failed", "error": str(exc)}


def run_matrix(
    *,
    models: list[str],
    imputations: list[str],
    availabilities: list[float],
    scale: str = "original",
    seeds: list[int] | None = None,
    synthetic: bool = False,
    max_sensors: int | None = None,
    outputs_dir: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    config_override: dict[str, Any] | None = None,
    execution_mode: str = "standard",
) -> list[dict[str, Any]]:
    """Run or resume a matrix of experiment conditions."""
    cfg = config_override if config_override is not None else load_config()
    root = get_project_root()
    outputs_root = Path(outputs_dir) if outputs_dir is not None else root / cfg["paths"]["outputs_dir"]

    if synthetic:
        syn_path = root / cfg["data"]["synthetic"]["output_path"]
        raw_df = load_processed_data(str(syn_path), timezone=cfg["data"]["timezone"], stage="raw")
    else:
        raw_df = load_canonical_research_dataset(cfg)

    if max_sensors is not None:
        keep_sensors = sorted(raw_df["sensor_id"].unique())[: int(max_sensors)]
        raw_df = raw_df[raw_df["sensor_id"].isin(keep_sensors)].reset_index(drop=True)

    splits = split_chronological(raw_df, cfg)
    seed_list = seeds if seeds is not None else [int(cfg["project"]["seed"])]

    results: list[dict[str, Any]] = []
    for seed in seed_list:
        for avail in availabilities:
            mask = generate_missing_mask(raw_df, availability=float(avail), seed=int(seed), config=cfg)
            for imp in imputations:
                for model_name in models:
                    run_id = make_run_id(
                        model=model_name,
                        imputation=imp,
                        availability=float(avail),
                        scale=scale,
                        seed=int(seed),
                    )
                    if dry_run:
                        results.append({"run_id": run_id, "status": "dry_run"})
                        continue
                    res = execute_single_run(
                        raw_df,
                        mask,
                        model_name=model_name,
                        imputation_method=imp,
                        availability=float(avail),
                        scale=scale,
                        seed=int(seed),
                        config=cfg,
                        splits=splits,
                        outputs_root=outputs_root,
                        overwrite=overwrite,
                        execution_mode=execution_mode,
                    )
                    results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Member 3 & 4 PM2.5 experiments.")
    parser.add_argument("--models", nargs="+", default=["all"], help="Model names or 'all'")
    parser.add_argument("--imputations", nargs="+", default=["all"], help="Imputation methods or 'all'")
    parser.add_argument("--availabilities", nargs="+", default=["all"], help="Availability levels or 'all'")
    parser.add_argument("--scale", default="original", choices=["original", "log_duan"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset for smoke testing")
    parser.add_argument("--max-sensors", type=int, default=None, help="Optional sensor cap for pilot/smoke")
    parser.add_argument("--outputs-dir", default=None, help="Optional outputs directory override")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if already completed")
    parser.add_argument("--dry-run", action="store_true", help="List planned runs without executing")
    args = parser.parse_args()

    models = list(ALL_MODELS) if args.models == ["all"] else args.models
    imputations = list(ALL_IMPUTATIONS) if args.imputations == ["all"] else args.imputations
    availabilities = (
        list(ALL_AVAILABILITIES)
        if args.availabilities == ["all"]
        else [float(a) for a in args.availabilities]
    )
    mode = "synthetic_smoke" if args.synthetic else "standard"
    results = run_matrix(
        models=models,
        imputations=imputations,
        availabilities=availabilities,
        scale=args.scale,
        seeds=args.seeds,
        synthetic=args.synthetic,
        max_sensors=args.max_sensors,
        outputs_dir=args.outputs_dir,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        execution_mode=mode,
    )
    summary = {s: sum(1 for r in results if r["status"] == s) for s in sorted({r["status"] for r in results})}
    print(f"Experiment runner finished ({len(results)} total): {summary}")


if __name__ == "__main__":
    main()
