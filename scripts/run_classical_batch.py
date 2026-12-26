"""Run the requested Member 3 real-data experiment matrix."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_config
from src.classical import (
    CLASSICAL_MODELS,
    load_canonical_or_wide_dataset,
    load_classical_config,
    run_classical_experiment,
    save_classical_experiment,
)


SEED = 42
AVAILABILITIES = (0.9, 0.6, 0.3)
IMPUTATIONS = ("none", "mean", "knn", "kriging")
OUTPUT_ROOT = REPO_ROOT / "outputs" / "classical_experiments" / "real_seed_42"
SUMMARY_COLUMNS = (
    "model",
    "availability",
    "method",
    "log",
    "MAE",
    "RMSE",
    "R2",
    "training rows",
    "test rows",
    "rows dropped",
)


def _case_config(log_transform: bool) -> dict[str, Any]:
    config = load_classical_config()
    config["seed"] = SEED
    config["transform"]["target"] = "log1p" if log_transform else "identity"
    config["rf"]["params"].update(
        {
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
            "n_jobs": -1,
        }
    )
    config["xgboost"]["params"].update(
        {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "tree_method": "hist",
            "n_jobs": -1,
        }
    )
    return config


def _case_path(availability: float, method: str, log_transform: bool) -> Path:
    target = "log1p" if log_transform else "identity"
    return OUTPUT_ROOT / (
        f"availability_{availability:g}_{method}_{target}_mask_{SEED}_run_{SEED}"
    )


def _run_signature(
    dataset_path: Path,
    provenance: dict[str, Any],
    availability: float,
    method: str,
    log_transform: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    signature = {
        "dataset_path": str(dataset_path.resolve()),
        "dataset_format": provenance["dataset_format"],
        "channel_rule": provenance["channel_rule"],
        "availability": availability,
        "imputation": method,
        "mask_seed": SEED,
        "run_seed": SEED,
        "models": list(CLASSICAL_MODELS),
        "log_transform": log_transform,
        "cross_validate": False,
        "feature_missing_policy": "native_nan",
        "tune": False,
        "configuration": config,
    }
    return signature


def _is_completed_case(
    output_dir: Path, signature: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None]:
    if not output_dir.exists():
        return False, None
    manifest_path = output_dir / "run_manifest.json"
    required_files = (
        output_dir / "predictions.csv",
        output_dir / "metrics.csv",
        output_dir / "cv_results.csv",
    )
    if not manifest_path.is_file() or not all(path.is_file() for path in required_files):
        return False, None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        return False, None
    saved_signature_data = manifest.get("run_signature")
    saved_signature = json.dumps(saved_signature_data, sort_keys=True, default=str)
    requested_signature = json.dumps(signature, sort_keys=True, default=str)
    if saved_signature != requested_signature:
        if isinstance(saved_signature_data, dict) and (
            "feature_missing_policy" not in saved_signature_data
        ):
            return False, None
        raise ValueError(
            f"Completed case exists with a different configuration: {output_dir}"
        )
    return True, manifest


def _summary_rows(
    output_dir: Path,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    metrics = pd.read_csv(output_dir / "metrics.csv")
    split = manifest["split"]
    rows: list[dict[str, Any]] = []
    for record in metrics.to_dict(orient="records"):
        rows.append(
            {
                "model": record["model"],
                "availability": record["availability"],
                "method": record["imputation"],
                "log": "yes" if manifest["log_transform"] else "no",
                "MAE": record["MAE"],
                "RMSE": record["RMSE"],
                "R2": record["R2"],
                "training rows": split["train_samples"],
                "test rows": split["test_samples"],
                "rows dropped": manifest["dropped_target_windows"],
            }
        )
    return rows


def _write_summary(rows: list[dict[str, Any]]) -> None:
    summary_path = OUTPUT_ROOT / "summary.csv"
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(summary_path, index=False)


def main() -> int:
    overall_started = time.perf_counter()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    shared_config = load_config()
    dataset_path = (
        REPO_ROOT
        / "data"
        / "processed"
        / "edmonton_pm25_aqms_2023_2024_wide.csv"
    )
    load_started = time.perf_counter()
    print(f"Loading real research data: {dataset_path}", flush=True)
    raw_df, provenance = load_canonical_or_wide_dataset(
        dataset_path, timezone=shared_config["data"]["timezone"]
    )
    print(
        f"Loaded {len(raw_df):,} rows, {raw_df['sensor_id'].nunique()} sensors "
        f"in {time.perf_counter() - load_started:.1f}s.",
        flush=True,
    )

    cases = [
        (availability, method, True)
        for availability in AVAILABILITIES
        for method in IMPUTATIONS
    ] + [(availability, "none", False) for availability in AVAILABILITIES]
    summary_rows: list[dict[str, Any]] = []
    for index, (availability, method, log_transform) in enumerate(cases, start=1):
        case_started = time.perf_counter()
        config = _case_config(log_transform)
        output_dir = _case_path(availability, method, log_transform)
        signature = _run_signature(
            dataset_path,
            provenance,
            availability,
            method,
            log_transform,
            config,
        )
        complete, manifest = _is_completed_case(output_dir, signature)
        print(
            f"\n[{index}/{len(cases)}] {availability:.0%} / {method} / "
            f"log={'log1p' if log_transform else 'off'}",
            flush=True,
        )
        if complete:
            print(f"SKIP completed case: {output_dir}", flush=True)
        else:
            print(f"RUN case; CV disabled; output={output_dir}", flush=True)
            result = run_classical_experiment(
                raw_df,
                availability=availability,
                imputation=method,
                mask_seed=SEED,
                run_seed=SEED,
                models=CLASSICAL_MODELS,
                config={"classical": config},
                tune=False,
                cross_validate=False,
                allow_missing_features=True,
                progress=lambda message: print(f"  {message}", flush=True),
            )
            result["run_signature"] = signature
            destination = save_classical_experiment(
                result, output_dir, dataset_provenance=provenance
            )
            manifest = json.loads(
                (destination / "run_manifest.json").read_text(encoding="utf-8")
            )
            print(
                f"SAVED predictions.csv, metrics.csv, run_manifest.json "
                f"| elapsed={time.perf_counter() - case_started:.1f}s",
                flush=True,
            )
            print(
                f"  retained={result['sequence_count']:,} "
                f"train={result['split']['train_samples']:,} "
                f"test={result['split']['test_samples']:,} "
                f"dropped={result['dropped_target_windows']:,}",
                flush=True,
            )
        if manifest is None:
            manifest = json.loads(
                (output_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
        summary_rows.extend(_summary_rows(output_dir, manifest))
        _write_summary(summary_rows)
        print(
            f"Case complete | elapsed={time.perf_counter() - case_started:.1f}s "
            f"overall={time.perf_counter() - overall_started:.1f}s",
            flush=True,
        )

    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    summary.to_csv(OUTPUT_ROOT / "summary.csv", index=False)
    print("\nFINAL RESULTS", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nSummary saved: {OUTPUT_ROOT / 'summary.csv'}", flush=True)
    print(
        f"Completed {len(cases)} cases ({len(summary)} model rows) "
        f"in {time.perf_counter() - overall_started:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
