"""Cross-model integration and experiment runner tests (Stage 2)."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.run_experiments import ALL_MODELS, run_matrix
from src.common.config import load_config
from src.experiments.protocol import PREDICTION_COLUMNS


def _smoke_cfg() -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["protocol"]["split"]["cv_folds"] = 2
    cfg["models"]["rf"]["param_grid"] = {
        "n_estimators": [10],
        "max_depth": [5],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
    }
    cfg["models"]["xgboost"]["search_mode"] = "exhaustive"
    cfg["models"]["xgboost"]["early_stopping_rounds"] = 3
    cfg["models"]["xgboost"]["param_grid"] = {
        "n_estimators": [10],
        "learning_rate": [0.1],
        "max_depth": [3],
        "subsample": [0.8],
        "colsample_bytree": [1.0],
        "gamma": [0],
        "reg_lambda": [1],
    }
    for name in ("cnn", "lstm", "lstm_am"):
        cfg["models"][name]["max_epochs"] = 2
        cfg["models"][name]["early_stopping_patience"] = 2
        cfg["models"][name]["batch_size"] = 16
    return cfg


class TestCrossModelIntegrationAndRunner(unittest.TestCase):
    def test_all_five_models_smoke_and_resume_duplicate_protection(self) -> None:
        cfg = _smoke_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"

            # 1. Dry-run verifies matrix planning
            dry = run_matrix(
                models=list(ALL_MODELS),
                imputations=["mean"],
                availabilities=[0.9],
                seeds=[42],
                synthetic=True,
                max_sensors=2,
                outputs_dir=out_dir,
                dry_run=True,
                config_override=cfg,
            )
            self.assertEqual(len(dry), 5)
            self.assertTrue(all(r["status"] == "dry_run" for r in dry))

            # 2. Run all 5 models on identical synthetic condition
            res = run_matrix(
                models=list(ALL_MODELS),
                imputations=["mean"],
                availabilities=[0.9],
                seeds=[42],
                synthetic=True,
                max_sensors=2,
                outputs_dir=out_dir,
                config_override=cfg,
                execution_mode="synthetic_smoke",
            )
            self.assertEqual(len(res), 5)
            self.assertTrue(all(r["status"] == "completed" for r in res))

            # Verify identical target timestamps & ground truth across all 5 models
            metrics_df = pd.read_csv(out_dir / "metrics" / "experiment_metrics.csv")
            self.assertEqual(len(metrics_df), 5)
            self.assertEqual(len(metrics_df["n_samples"].unique()), 1)

            ref_keys = None
            for r in res:
                pred_df = pd.read_csv(out_dir / "predictions" / f"{r['run_id']}.csv")
                self.assertEqual(tuple(pred_df.columns), PREDICTION_COLUMNS)
                keys = list(zip(pred_df["sensor_id"].astype(str), pred_df["target_timestamp"].astype(str)))
                if ref_keys is None:
                    ref_keys = keys
                else:
                    self.assertEqual(keys, ref_keys)

            # 3. Re-running without overwrite skips all 5 completed runs cleanly
            res_skip = run_matrix(
                models=list(ALL_MODELS),
                imputations=["mean"],
                availabilities=[0.9],
                seeds=[42],
                synthetic=True,
                max_sensors=2,
                outputs_dir=out_dir,
                config_override=cfg,
            )
            self.assertTrue(all(r["status"] == "skipped_completed" for r in res_skip))

            # 4. Failure handling logs failed status without touching metrics_csv
            res_fail = run_matrix(
                models=["invalid_model"],
                imputations=["mean"],
                availabilities=[0.9],
                seeds=[42],
                synthetic=True,
                max_sensors=2,
                outputs_dir=out_dir,
                config_override=cfg,
            )
            self.assertEqual(res_fail[0]["status"], "failed")
            fail_log = json.loads((out_dir / "logs" / f"{res_fail[0]['run_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_log["status"], "failed")
            self.assertEqual(len(pd.read_csv(out_dir / "metrics" / "experiment_metrics.csv")), 5)
