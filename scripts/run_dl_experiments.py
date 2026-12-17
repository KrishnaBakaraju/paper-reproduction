"""Safe CLI entrypoint for Member 4 deep-learning experiments.

By default this script refuses to launch the full 36-cell matrix silently:
- Pass ``--smoke`` for a minimal 1-cell software-integration run on synthetic data.
- Pass ``--dataset <path>`` for targeted cells (defaults to 1 cell: 0.9, none, cnn).
- Pass ``--run-matrix`` explicitly alongside ``--dataset`` to expand defaults to
  all configured availabilities, imputations, and DL models.

Usage examples:
    python scripts/run_dl_experiments.py --smoke
    python scripts/run_dl_experiments.py --dataset data/synthetic/synthetic_pm25_90d.csv --synthetic --models cnn --imputations mean --availabilities 0.9 --epochs 2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.missingness.imputation import VALID_IMPUTATION_METHODS
from src.models.runner import (
    VALID_KRIGING_VARIOGRAM_MODES,
    load_experiment_config,
    run_dl_experiment_matrix,
)
from src.models.training import (
    VALID_DL_MODELS,
    VALID_SPLIT_BOUNDARY_MODES,
    VALID_TARGET_TRANSFORMS,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Member 4 deep-learning PM2.5 experiments safely."
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to canonical 12-column CSV dataset (required unless --smoke is set).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for cell outputs and experiment_index.json.",
    )
    parser.add_argument(
        "--availabilities",
        nargs="+",
        type=float,
        default=None,
        help="Data availability levels in (0, 1], e.g. 0.9 0.6 0.3.",
    )
    parser.add_argument(
        "--imputations",
        nargs="+",
        choices=list(VALID_IMPUTATION_METHODS),
        default=None,
        help="Imputation methods to evaluate.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(VALID_DL_MODELS),
        default=None,
        help="Deep-learning models to train (cnn, lstm, lstm_am).",
    )
    parser.add_argument(
        "--run-matrix",
        action="store_true",
        help="Expand unspecified --availabilities/--imputations/--models to the full config matrix.",
    )
    parser.add_argument(
        "--mask-seed",
        type=int,
        default=None,
        help="Deterministic seed for artificial missingness mask generation.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Training random seeds (defaults to models.experiment.run_seeds in configs/models.yaml).",
    )
    parser.add_argument(
        "--split-fractions",
        nargs=3,
        type=float,
        metavar=("TRAIN", "VAL", "TEST"),
        default=None,
        help="Chronological split fractions summing to 1.0 (e.g. 0.72 0.08 0.20).",
    )
    parser.add_argument(
        "--boundary-mode",
        choices=list(VALID_SPLIT_BOUNDARY_MODES),
        default=None,
        help="Chronological split boundary mode ('global_timestamp' or 'per_sensor_count').",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional max epochs override (>= 1) applied to selected models.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override (>= 1) applied to selected models.",
    )
    parser.add_argument(
        "--met-nan-policy",
        choices=["drop", "ffill"],
        default=None,
        help="Optional override for sequence meteorological NaN handling.",
    )
    parser.add_argument(
        "--kriging-variogram-mode",
        choices=list(VALID_KRIGING_VARIOGRAM_MODES),
        default=None,
        help="Kriging variogram mode ('config_default' or 'per_timestamp_ols').",
    )
    parser.add_argument(
        "--pm25-target",
        choices=list(VALID_TARGET_TRANSFORMS),
        default=None,
        help="PM2.5 target transformation ('log1p' or 'none'; inherits configs/models.yaml when omitted).",
    )
    cov_group = parser.add_mutually_exclusive_group()
    cov_group.add_argument(
        "--require-full-sensor-coverage",
        dest="require_full_sensor_coverage",
        action="store_true",
        default=None,
        help="Reject runs before training if any original sensor has zero test sequences.",
    )
    cov_group.add_argument(
        "--allow-partial-sensor-coverage",
        dest="require_full_sensor_coverage",
        action="store_false",
        default=None,
        help="Allow partial sensor test coverage with a warning (overrides YAML require_full_sensor_coverage=true).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells with an existing completed run_manifest.json and validated artifacts.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing cell outputs and experiment_index.json.",
    )
    ckpt_group = parser.add_mutually_exclusive_group()
    ckpt_group.add_argument(
        "--save-checkpoints",
        dest="save_checkpoints",
        action="store_true",
        default=None,
        help="Save best Keras model checkpoints per cell.",
    )
    ckpt_group.add_argument(
        "--no-checkpoints",
        dest="save_checkpoints",
        action="store_false",
        help="Disable saving Keras model checkpoints.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run a minimal 1-epoch software-testing smoke test on the repository synthetic dataset "
            "(cannot be combined with --dataset; never report synthetic outputs as research results)."
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Explicitly mark dataset outputs as synthetic software-testing data.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on first failed cell instead of recording failure and continuing.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Keras training verbosity (0=silent, 1=progress, 2=per-epoch).",
    )
    return parser


def _validate_cli_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate CLI numerical ranges and conflicting options before execution."""
    if args.epochs is not None and args.epochs < 1:
        parser.error(f"--epochs must be >= 1, got {args.epochs}.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}.")
    if args.availabilities is not None:
        for avail in args.availabilities:
            if not math.isfinite(avail) or not (0.0 < avail <= 1.0):
                parser.error(f"--availabilities values must be in (0.0, 1.0], got {avail!r}.")
        if len(set(args.availabilities)) != len(args.availabilities):
            parser.error(f"--availabilities contains duplicate values: {args.availabilities}.")
    if args.imputations is not None and len(set(args.imputations)) != len(args.imputations):
        parser.error(f"--imputations contains duplicate values: {args.imputations}.")
    if args.models is not None and len(set(args.models)) != len(args.models):
        parser.error(f"--models contains duplicate values: {args.models}.")
    if args.seeds is not None and len(set(args.seeds)) != len(args.seeds):
        parser.error(f"--seeds contains duplicate values: {args.seeds}.")
    if args.split_fractions is not None:
        tr, va, te = args.split_fractions
        if not all(math.isfinite(x) for x in (tr, va, te)):
            parser.error("--split-fractions values must be finite.")
        if not (0.0 < tr < 1.0) or not (0.0 <= va < 1.0) or not (0.0 < te < 1.0):
            parser.error(
                f"--split-fractions must satisfy 0<train<1, 0<=val<1, 0<test<1; got {args.split_fractions}."
            )
        if abs((tr + va + te) - 1.0) > 1e-6:
            parser.error(
                f"--split-fractions must sum to 1.0, got {tr + va + te:.6f}."
            )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_cli_args(parser, args)

    cfg = load_experiment_config()
    if args.smoke:
        if args.dataset is not None:
            parser.error("--smoke cannot be combined with --dataset; it always uses the configured synthetic dataset.")
        if args.run_matrix:
            parser.error("--smoke cannot be combined with --run-matrix.")
        dataset_path = str(REPO_ROOT / cfg["data"]["synthetic"]["output_path"])
        output_dir = args.output_dir or str(REPO_ROOT / "outputs" / "dl_experiments" / "synthetic_smoke")
        availabilities = args.availabilities or [0.9]
        imputations = args.imputations or ["mean"]
        models = args.models or ["cnn"]
        epochs_override = args.epochs if args.epochs is not None else 1
        save_checkpoints = False if args.save_checkpoints is None else args.save_checkpoints
        is_synthetic = True
    else:
        if args.dataset is None:
            parser.error("Provide --dataset <path> (or use --smoke for synthetic testing).")
        dataset_path = args.dataset
        output_dir = args.output_dir or str(REPO_ROOT / "outputs" / "dl_experiments" / "run")
        if args.run_matrix:
            availabilities = args.availabilities
            imputations = args.imputations
            models = args.models
        else:
            # Safe defaults: do not accidentally launch 36 experiments
            availabilities = args.availabilities or [0.9]
            imputations = args.imputations or ["none"]
            models = args.models or ["cnn"]
        epochs_override = args.epochs
        save_checkpoints = args.save_checkpoints
        is_synthetic = True if args.synthetic else None

    overrides: dict[str, Any] = {"models": {}}
    if args.met_nan_policy is not None:
        overrides["models"]["sequence"] = {"met_nan_policy": args.met_nan_policy}
    if args.pm25_target is not None:
        overrides["models"]["transform"] = {"pm25_target": args.pm25_target}

    split_ovr: dict[str, Any] = {}
    if args.split_fractions is not None:
        tr, va, te = args.split_fractions
        split_ovr["train_fraction"] = float(tr)
        split_ovr["val_fraction"] = float(va)
        split_ovr["test_fraction"] = float(te)
    if args.boundary_mode is not None:
        split_ovr["boundary_mode"] = args.boundary_mode
    if split_ovr:
        overrides["models"]["split"] = split_ovr

    selected_models = models if models is not None else list(VALID_DL_MODELS)
    for m_name in selected_models:
        m_ovr: dict[str, Any] = {}
        if epochs_override is not None:
            m_ovr["epochs"] = int(epochs_override)
        if args.batch_size is not None:
            m_ovr["batch_size"] = int(args.batch_size)
        if m_ovr:
            overrides["models"][m_name] = m_ovr

    if not overrides["models"]:
        overrides = {}

    try:
        index_payload = run_dl_experiment_matrix(
            dataset_path=dataset_path,
            output_dir=output_dir,
            config=overrides or None,
            availabilities=availabilities,
            imputations=imputations,
            models=models,
            mask_seed=args.mask_seed,
            run_seeds=args.seeds,
            save_checkpoints=save_checkpoints,
            kriging_variogram_mode=args.kriging_variogram_mode,
            require_full_sensor_coverage=args.require_full_sensor_coverage,
            is_synthetic=is_synthetic,
            resume=args.resume,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            verbose=args.verbose,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.exit(status=2, message=f"Error: {exc}\n")

    print(f"DL Experiment Run Complete | output_dir={index_payload['output_dir']}")
    print(f"  is_synthetic        : {index_payload['is_synthetic']}")
    print(f"  strict_leakage_free : {index_payload['strict_leakage_free']}")
    cov = index_payload.get("sensor_coverage_summary", {})
    print(f"  evaluation_coverage : {cov.get('evaluation_coverage_status', 'unknown')}")
    if cov.get("sensors_missing_test_anywhere"):
        print(f"  sensors_missing_test: {cov['sensors_missing_test_anywhere']}")
    print(f"  status_counts       : {index_payload['status_counts']}")
    if index_payload["unresolved_leakage_risks"]:
        print("  unresolved_risks:")
        for risk in index_payload["unresolved_leakage_risks"]:
            print(f"    - {risk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
