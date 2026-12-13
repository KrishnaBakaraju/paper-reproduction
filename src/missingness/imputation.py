"""Unified imputation dispatcher and diagnostics for Member 2.

Implements the contract's shared signature:
    impute_pm25(df: pd.DataFrame, method: str, config: dict) -> pd.DataFrame
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_project_root, load_config
from src.common.schema import load_processed_data, validate_processed_data
from src.missingness.knn import impute_knn
from src.missingness.kriging import impute_kriging
from src.missingness.masks import apply_missing_mask, generate_missing_mask, summarize_mask
from src.missingness.mean import impute_mean


VALID_IMPUTATION_METHODS: tuple[str, ...] = ("none", "mean", "knn", "kriging")


def _extract_none_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    if "missingness" in config and isinstance(config["missingness"], dict):
        imp = config["missingness"].get("imputation", {})
        if isinstance(imp, dict) and "none" in imp:
            return dict(imp["none"])
    if "imputation" in config and isinstance(config["imputation"], dict):
        return dict(config["imputation"].get("none", {}))
    return {}


def apply_no_imputation_baseline(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the configurable no-imputation baseline deletion policy."""
    none_cfg = _extract_none_cfg(config)
    policy = str(none_cfg.get("deletion_policy", "drop_missing_pm25_rows"))

    result = df.copy(deep=True)
    initial_rows = int(len(result))

    if policy == "drop_missing_pm25_rows":
        result = result[result["pm25"].notna()].copy()
    elif policy == "drop_any_feature_na_rows":
        feature_cols = [
            "pm25",
            "temperature_c",
            "relative_humidity_pct",
            "wind_speed_mps",
            "wind_direction_deg",
            "latitude",
            "longitude",
            "altitude_m",
        ]
        result = result.dropna(subset=feature_cols).copy()
    elif policy == "keep_na":
        pass
    else:
        raise ValueError(
            f"Unsupported no-imputation deletion_policy={policy!r}; "
            "expected 'drop_missing_pm25_rows', 'drop_any_feature_na_rows', or 'keep_na'."
        )

    return result, {
        "method": "none",
        "deletion_policy": policy,
        "rows_before": initial_rows,
        "rows_after": int(len(result)),
        "rows_removed": initial_rows - int(len(result)),
        "imputed_count": 0,
        "observations_used_per_imputed_row": [],
    }


def impute_pm25_with_diagnostics(
    df: pd.DataFrame,
    method: str,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute missing PM2.5 and return both the imputed DataFrame and estimator metadata."""
    if method not in VALID_IMPUTATION_METHODS:
        raise ValueError(
            f"Unsupported imputation method={method!r}; "
            f"expected one of {VALID_IMPUTATION_METHODS}."
        )

    validate_processed_data(df, stage="masked", allow_extra_columns=True)

    # Snapshot non-missing pm25 values to guarantee observed/unmasked values are never overwritten
    pre_non_null = df["pm25"].notna().to_numpy(dtype=bool)
    pre_pm25 = df["pm25"].to_numpy(dtype=np.float64, copy=True)

    if method == "none":
        out_df, est_meta = apply_no_imputation_baseline(df, config)
    elif method == "mean":
        out_df, est_meta = impute_mean(df, config)
    elif method == "knn":
        out_df, est_meta = impute_knn(df, config)
    else:
        out_df, est_meta = impute_kriging(df, config)

    # Verify pm25_observed was never modified and non-null values were never overwritten
    if method != "none" or est_meta["deletion_policy"] == "keep_na":
        if not out_df["pm25_observed"].equals(df["pm25_observed"]):
            raise AssertionError("Imputation must never modify 'pm25_observed'.")
        post_pm25 = out_df["pm25"].to_numpy(dtype=np.float64, copy=False)
        if not np.allclose(post_pm25[pre_non_null], pre_pm25[pre_non_null], equal_nan=False):
            raise AssertionError("Imputation must never overwrite non-missing PM2.5 values.")

    validate_processed_data(
        out_df,
        stage="imputed",
        allow_extra_columns=True,
        allow_empty=(method == "none"),
    )
    return out_df, est_meta


def impute_pm25(
    df: pd.DataFrame,
    method: str,
    config: dict,
) -> pd.DataFrame:
    """Shared contract interface: impute missing PM2.5 under the specified method."""
    out_df, _ = impute_pm25_with_diagnostics(df, method=method, config=config)
    return out_df


def compute_imputation_diagnostics(
    raw_df: pd.DataFrame,
    masked_df: pd.DataFrame,
    imputed_df: pd.DataFrame,
    mask: pd.DataFrame,
    *,
    method: str,
    estimator_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build full condition diagnostics keeping original and artificial masks separate."""
    mask_summary = summarize_mask(raw_df, mask)
    obs_used = estimator_meta.get("observations_used_per_imputed_row", [])

    if method == "none" and estimator_meta.get("deletion_policy") != "keep_na":
        imputed_count = 0
        remaining_missing = 0
        per_sensor_imputed = {
            str(sid): {
                "retained_rows": int((imputed_df["sensor_id"] == sid).sum()),
                "imputed_count": 0,
                "remaining_missing": 0,
            }
            for sid in sorted(raw_df["sensor_id"].unique().tolist())
        }
    else:
        was_missing = masked_df["pm25"].isna().to_numpy(dtype=bool)
        now_present = imputed_df["pm25"].notna().to_numpy(dtype=bool)
        now_missing = imputed_df["pm25"].isna().to_numpy(dtype=bool)
        imputed_flags = was_missing & now_present
        imputed_count = int(imputed_flags.sum())
        remaining_missing = int(now_missing.sum())

        per_sensor_imputed = {}
        for sid, grp_idx in imputed_df.groupby("sensor_id", sort=True).groups.items():
            pos = imputed_df.index.get_indexer(grp_idx)
            per_sensor_imputed[str(sid)] = {
                "imputed_count": int(imputed_flags[pos].sum()),
                "remaining_missing": int(now_missing[pos].sum()),
            }

    return {
        "method": method,
        "original_availability": mask_summary["original_availability"],
        "requested_availability": mask_summary["requested_availability"],
        "achieved_overall_availability": mask_summary["achieved_overall_availability"],
        "achieved_observed_availability": mask_summary["achieved_observed_availability"],
        "originally_missing_count": mask_summary["originally_missing_count"],
        "artificially_masked_count": mask_summary["artificially_masked_count"],
        "imputed_count": imputed_count,
        "remaining_missing_count": remaining_missing,
        "dropped_missing_count": int(estimator_meta.get("rows_removed", 0)),
        "estimator_observations_summary": {
            "total_imputed_rows": len(obs_used),
            "min_observations_used": int(min(obs_used)) if obs_used else 0,
            "mean_observations_used": round(float(np.mean(obs_used)), 3) if obs_used else 0.0,
            "max_observations_used": int(max(obs_used)) if obs_used else 0,
        },
        "estimator_meta": {
            k: v for k, v in estimator_meta.items() if k != "observations_used_per_imputed_row"
        },
        "per_sensor_mask": mask_summary["per_sensor"],
        "per_sensor_imputation": per_sensor_imputed,
    }


def run_synthetic_integration(
    config: dict[str, Any] | None = None,
    *,
    output_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Run all 3 availability levels x 4 imputation methods on synthetic data and save diagnostics."""
    cfg = config if config is not None else load_config()
    root = get_project_root()
    miss_cfg = cfg["missingness"]
    syn_path = root / cfg["data"]["synthetic"]["output_path"]
    raw_df = load_processed_data(str(syn_path), timezone=cfg["data"]["timezone"], stage="raw")

    seed = int(miss_cfg.get("seed", 42))
    avail_levels = [float(a) for a in miss_cfg["availability_levels"]]
    methods = [str(m) for m in miss_cfg["imputation_methods"]]

    results: list[dict[str, Any]] = []
    for avail in avail_levels:
        mask = generate_missing_mask(raw_df, availability=avail, seed=seed, config=cfg)
        masked_df = apply_missing_mask(raw_df, mask)
        for method in methods:
            imputed_df, est_meta = impute_pm25_with_diagnostics(
                masked_df, method=method, config=cfg
            )
            diag = compute_imputation_diagnostics(
                raw_df,
                masked_df,
                imputed_df,
                mask,
                method=method,
                estimator_meta=est_meta,
            )
            results.append(diag)

    dest = (
        Path(output_path)
        if output_path is not None
        else root / cfg["paths"]["outputs_dir"] / "metrics" / "missingness_synthetic_diagnostics.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "purpose": "Synthetic software-integration diagnostics ONLY (not research results).",
        "dataset_path": str(cfg["data"]["synthetic"]["output_path"]),
        "seed": seed,
        "conditions": results,
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results, dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Member 2 missingness & imputation integration on synthetic data."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for diagnostics JSON.",
    )
    args = parser.parse_args()

    results, dest = run_synthetic_integration(output_path=args.output)
    print(f"Completed {len(results)} synthetic conditions. Diagnostics: {dest}")
    for r in results:
        print(
            f"  avail={r['requested_availability']:.1f} method={r['method']:7s} "
            f"masked={r['artificially_masked_count']:5d} imputed={r['imputed_count']:5d} "
            f"remaining_na={r['remaining_missing_count']:5d} "
            f"mean_obs_used={r['estimator_observations_summary']['mean_observations_used']}"
        )


if __name__ == "__main__":
    main()
