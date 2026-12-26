"""Safe CLI for Member 3 Random Forest and XGBoost experiments."""

from __future__ import annotations

import argparse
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
    _apply_paper_best_parameters,
    run_classical_experiment,
    save_classical_experiment,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Member 3 Random Forest and XGBoost experiments."
    )
    parser.add_argument("--dataset", default=None, help="Canonical or wide ATM-channel CSV.")
    parser.add_argument("--output-dir", default=None, help="Directory for experiment artifacts.")
    parser.add_argument("--availability", type=float, default=0.9)
    parser.add_argument(
        "--imputation",
        choices=["none", "mean", "knn", "kriging"],
        default=None,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(CLASSICAL_MODELS),
        default=list(CLASSICAL_MODELS),
    )
    parser.add_argument("--mask-seed", type=int, default=42)
    parser.add_argument("--run-seed", type=int, default=42)
    parser.add_argument(
        "--paper-best",
        action="store_true",
        help="Use the configured paper-best RF and XGBoost parameters without grid search.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse a matching completed case in its output directory.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run the full paper-reported grids with five time-ordered folds; this can be expensive.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small synthetic software check; never use its results as research results.",
    )
    parser.add_argument(
        "--smoke-hours",
        type=int,
        default=240,
        help="Number of synthetic hourly timestamps per sensor for --smoke (minimum 48).",
    )
    parser.add_argument(
        "--smoke-estimators",
        type=int,
        default=8,
        help="Small tree count for each model during --smoke.",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 0.0 < args.availability <= 1.0:
        parser.error("--availability must be in (0, 1].")
    if args.mask_seed < 0 or args.run_seed < 0:
        parser.error("--mask-seed and --run-seed must be non-negative.")
    if args.smoke and args.dataset is not None:
        parser.error("--smoke uses the configured synthetic dataset; do not pass --dataset.")
    if not args.smoke and args.dataset is None:
        parser.error("Provide --dataset <path> or use --smoke.")
    if args.smoke_hours < 48:
        parser.error("--smoke-hours must be at least 48.")
    if args.smoke_estimators < 1:
        parser.error("--smoke-estimators must be positive.")
    if args.tune and args.smoke:
        parser.error("--tune is intentionally disabled for the small --smoke run.")
    if args.tune and args.paper_best:
        parser.error("--paper-best and --tune cannot be used together.")
    if args.smoke and args.paper_best:
        parser.error("--paper-best is for real-data runs, not the smoke test.")


def main(argv: list[str] | None = None) -> int:
    started_at = time.perf_counter()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)

    print("Loading shared and Member 3 configuration...", flush=True)
    shared_config = load_config()
    classical_config = load_classical_config()
    effective_imputation = args.imputation or ("mean" if args.smoke else "none")
    if args.smoke:
        dataset_path = REPO_ROOT / shared_config["data"]["synthetic"]["output_path"]
        output_dir = Path(
            args.output_dir
            or REPO_ROOT / "outputs" / "classical_experiments" / "synthetic_smoke"
        )
    else:
        dataset_path = Path(args.dataset)
        output_dir = Path(
            args.output_dir
            or (
                REPO_ROOT
                / "outputs"
                / "classical_experiments"
                / "real"
                / (
                    f"availability_{args.availability:g}_{effective_imputation}"
                    f"_mask_{args.mask_seed}_run_{args.run_seed}"
                    f"{'_paper_best' if args.paper_best else ''}"
                )
            )
        )

    print(f"Loading dataset: {dataset_path}", flush=True)
    raw_df, provenance = load_canonical_or_wide_dataset(
        dataset_path,
        timezone=shared_config["data"]["timezone"],
    )
    print(
        f"Loaded {len(raw_df)} canonical rows ({provenance['dataset_format']}); "
        f"imputation={effective_imputation}.",
        flush=True,
    )
    if args.paper_best:
        classical_config = _apply_paper_best_parameters(classical_config)
    if args.smoke:
        first_timestamp = raw_df["timestamp"].min()
        keep = raw_df["timestamp"] < first_timestamp + pd.Timedelta(hours=args.smoke_hours)
        raw_df = raw_df.loc[keep].reset_index(drop=True)
        classical_config["rf"]["params"].update(
            {"n_estimators": args.smoke_estimators, "max_depth": 4, "n_jobs": 1}
        )
        classical_config["xgboost"]["params"].update(
            {"n_estimators": args.smoke_estimators, "max_depth": 3, "n_jobs": 1}
        )
        classical_config["early_stopping"]["rounds"] = 2

    merged_config: dict[str, Any] = {
        **shared_config,
        "classical": classical_config,
    }
    run_signature = {
        "dataset_path": str(dataset_path.resolve()),
        "dataset_format": provenance["dataset_format"],
        "channel_rule": provenance["channel_rule"],
        "availability": float(args.availability),
        "imputation": effective_imputation,
        "mask_seed": int(args.mask_seed),
        "run_seed": int(args.run_seed),
        "models": list(args.models),
        "paper_best": bool(args.paper_best),
        "tune": bool(args.tune),
        "configuration": classical_config,
    }
    if output_dir.exists():
        if not args.resume:
            parser.error(
                f"Output directory already exists: {output_dir}. "
                "Use --resume for a matching completed case or choose another directory."
            )
        manifest_path = output_dir / "run_manifest.json"
        expected_files = (
            output_dir / "predictions.csv",
            output_dir / "metrics.csv",
            output_dir / "cv_results.csv",
        )
        if not manifest_path.is_file() or not all(path.is_file() for path in expected_files):
            parser.error(
                f"Output directory is incomplete and cannot be resumed: {output_dir}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != "completed"
            or json.dumps(manifest.get("run_signature"), sort_keys=True, default=str)
            != json.dumps(run_signature, sort_keys=True, default=str)
        ):
            parser.error(
                f"Completed output does not match the requested case: {output_dir}"
            )
        print(f"Matching completed case found; no rerun needed | output_dir={output_dir}")
        print(pd.read_csv(output_dir / "metrics.csv").to_string(index=False))
        return 0

    print(
        f"Running models {', '.join(args.models)}; output will be saved to {output_dir}.",
        flush=True,
    )
    try:
        result = run_classical_experiment(
            raw_df,
            availability=args.availability,
            imputation=effective_imputation,
            mask_seed=args.mask_seed,
            run_seed=args.run_seed,
            models=args.models,
            config=merged_config,
            tune=args.tune,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(status=2, message=f"Error: {exc}\n")
    result["run_signature"] = run_signature
    result["elapsed_seconds"] = float(time.perf_counter() - started_at)
    destination = save_classical_experiment(
        result,
        output_dir,
        dataset_provenance=provenance,
        is_synthetic=bool(args.smoke),
    )
    print(f"Classical experiment complete | output_dir={destination}")
    print(f"  synthetic  : {bool(args.smoke)}")
    print(f"  leakage-free: {not result['split']['has_temporal_overlap']}")
    print(f"  split      : {result['split']}")
    print(
        "  rows       : "
        f"{result['sequence_count']} retained / "
        f"{result['candidate_target_windows']} candidate windows; "
        f"{result['dropped_target_windows']} dropped; "
        f"{result['masked_train_targets_excluded']} masked training labels excluded"
    )
    print(f"  elapsed    : {result['elapsed_seconds']:.1f} seconds")
    print(f"  metrics    :\n{result['metrics'].to_string(index=False)}")
    print(f"  metrics    : {destination / 'metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
