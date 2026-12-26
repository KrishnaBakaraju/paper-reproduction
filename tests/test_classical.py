"""Focused tests for Member 3 classical-model data and experiment pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import CANONICAL_COLUMNS, load_processed_data, validate_processed_data
from src.classical import (
    PREDICTION_COLUMNS,
    _apply_paper_best_parameters,
    _resolve_leakage_safe_imputation_config,
    adapt_wide_atm_to_canonical,
    assign_chronological_split,
    build_ml_features,
    load_classical_config,
    make_time_ordered_folds,
    predict_model,
    software_versions,
    run_classical_experiment,
    save_classical_experiment,
)


class TestClassicalFeatureWindows(unittest.TestCase):
    def test_paper_best_parameters_are_available_without_grid_search(self) -> None:
        cfg = _apply_paper_best_parameters()
        self.assertEqual(
            {
                key: cfg["rf"]["params"][key]
                for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf")
            },
            {
                "n_estimators": 300,
                "max_depth": 40,
                "min_samples_split": 2,
                "min_samples_leaf": 4,
            },
        )
        self.assertEqual(
            {
                key: cfg["xgboost"]["params"][key]
                for key in ("n_estimators", "learning_rate", "max_depth", "subsample")
            },
            {
                "n_estimators": 2000,
                "learning_rate": 0.05,
                "max_depth": 12,
                "subsample": 0.8,
            },
        )

    def test_kriging_pooled_variogram_is_made_split_safe(self) -> None:
        shared = load_config()
        resolved, assumptions = _resolve_leakage_safe_imputation_config(
            "kriging", shared
        )
        self.assertEqual(
            resolved["missingness"]["imputation"]["kriging"]["variogram_fitting"],
            "per_timestamp_ols",
        )
        self.assertEqual(
            resolved["missingness"]["imputation"]["kriging"]["min_observations"],
            3,
        )
        self.assertEqual(
            shared["missingness"]["imputation"]["kriging"]["variogram_fitting"],
            "pooled_empirical_ols",
        )
        self.assertTrue(any("train/test boundary" in item for item in assumptions))

    def test_masked_target_uses_raw_truth_but_input_window_uses_imputed_value(self) -> None:
        timestamps = pd.date_range("2023-06-01T00:00:00Z", periods=27, freq="1h")
        raw = pd.DataFrame(
            {
                "timestamp": timestamps,
                "sensor_id": pd.Series(["S1"] * len(timestamps), dtype="string"),
                "aqms_id": pd.Series(["A1"] * len(timestamps), dtype="string"),
                "pm25": np.arange(10.0, 37.0),
                "temperature_c": np.full(len(timestamps), 15.0),
                "relative_humidity_pct": np.full(len(timestamps), 50.0),
                "wind_speed_mps": np.full(len(timestamps), 2.0),
                "wind_direction_deg": np.full(len(timestamps), 180.0),
                "latitude": np.full(len(timestamps), 53.5),
                "longitude": np.full(len(timestamps), -113.5),
                "altitude_m": np.full(len(timestamps), 660.0),
                "pm25_observed": np.ones(len(timestamps), dtype=bool),
            },
            columns=list(CANONICAL_COLUMNS),
        )
        validate_processed_data(raw, stage="raw")
        mask = pd.DataFrame(
            {
                "timestamp": raw["timestamp"],
                "sensor_id": raw["sensor_id"],
                "artificially_masked": raw["timestamp"] == timestamps[24],
            },
            index=raw.index,
        )
        masked = raw.copy()
        masked.loc[mask["artificially_masked"], "pm25"] = np.nan
        imputed = masked.copy()
        imputed.loc[mask["artificially_masked"], "pm25"] = 999.0
        X, y = build_ml_features(imputed, {"seed": 42}, mask=mask, raw_df=raw)
        self.assertEqual(X.shape[1], 24 * 8)
        self.assertEqual(X.index.names, ["sensor_id", "target_timestamp"])
        masked_target_key = ("S1", timestamps[24])
        self.assertIn(masked_target_key, X.index)
        self.assertAlmostEqual(float(y.loc[masked_target_key]), 34.0)
        next_target_key = ("S1", timestamps[25])
        self.assertAlmostEqual(float(X.loc[next_target_key, "pm25_lag_1"]), 999.0)
        self.assertNotAlmostEqual(
            float(X.loc[next_target_key, "pm25_lag_1"]),
            float(raw.loc[24, "pm25"]),
        )
        self.assertTrue(np.isfinite(X.to_numpy()).all())
        self.assertTrue(np.isfinite(y.to_numpy()).all())

    def test_global_train_test_split_and_five_expanding_folds(self) -> None:
        metadata = pd.DataFrame(
            {
                "sensor_id": pd.Series(["S1"] * 100, dtype="string"),
                "target_timestamp": pd.date_range(
                    "2023-01-01T00:00:00Z", periods=100, freq="1h"
                ),
            }
        )
        splits = assign_chronological_split(metadata)
        train = np.flatnonzero((splits == "train").to_numpy())
        test = np.flatnonzero((splits == "test").to_numpy())
        self.assertEqual(len(train), 80)
        self.assertEqual(len(test), 20)
        self.assertLess(
            metadata.iloc[train]["target_timestamp"].max(),
            metadata.iloc[test]["target_timestamp"].min(),
        )
        folds = make_time_ordered_folds(metadata, train)
        self.assertEqual(len(folds), 5)
        for fit_pos, validation_pos in folds:
            self.assertLess(
                metadata.iloc[fit_pos]["target_timestamp"].max(),
                metadata.iloc[validation_pos]["target_timestamp"].min(),
            )
            self.assertLess(
                metadata.iloc[validation_pos]["target_timestamp"].max(),
                metadata.iloc[test]["target_timestamp"].min(),
            )

    def test_atm_adapter_uses_both_valid_channels_only(self) -> None:
        wide = pd.DataFrame(
            {
                "timestamp": pd.date_range("2023-01-01T00:00:00Z", periods=2, freq="1h"),
                "sensor_id": pd.Series(["S1", "S1"], dtype="string"),
                "aqms_id": pd.Series(["A1", "A1"], dtype="string"),
                "pm25_atm_a": [10.0, 20.0],
                "pm25_atm_b": [14.0, np.nan],
                "pm25_atm_a_observed": [True, True],
                "pm25_atm_b_observed": [True, False],
                "temperature_c": [15.0, 15.0],
                "relative_humidity_pct": [50.0, 50.0],
                "wind_speed_mps": [2.0, 2.0],
                "wind_direction_deg": [180.0, 180.0],
                "latitude": [53.5, 53.5],
                "longitude": [-113.5, -113.5],
                "altitude_m": [660.0, 660.0],
            }
        )
        canonical = adapt_wide_atm_to_canonical(wide)
        self.assertEqual(float(canonical["pm25"].iloc[0]), 12.0)
        self.assertTrue(bool(canonical["pm25_observed"].iloc[0]))
        self.assertTrue(np.isnan(canonical["pm25"].iloc[1]))
        self.assertFalse(bool(canonical["pm25_observed"].iloc[1]))


class TestSmallSyntheticClassicalRun(unittest.TestCase):
    def test_tiny_rf_xgboost_run_is_chronological_and_writes_contract_outputs(self) -> None:
        shared = load_config()
        raw = load_processed_data(shared["data"]["synthetic"]["output_path"])
        end = raw["timestamp"].min() + pd.Timedelta(hours=240)
        raw = raw.loc[raw["timestamp"] < end].reset_index(drop=True)
        cfg = load_classical_config()
        cfg["rf"]["params"].update(
            {"n_estimators": 8, "max_depth": 4, "min_samples_leaf": 2, "n_jobs": 1}
        )
        cfg["xgboost"]["params"].update(
            {"n_estimators": 8, "max_depth": 3, "n_jobs": 1, "tree_method": "hist"}
        )
        cfg["early_stopping"]["rounds"] = 2

        result = run_classical_experiment(
            raw,
            availability=0.9,
            imputation="mean",
            mask_seed=42,
            run_seed=42,
            models=("rf", "xgboost"),
            config={"classical": cfg},
        )

        self.assertEqual(set(result["models"]), {"rf", "xgboost"})
        self.assertEqual(result["cv_results"]["fold"].nunique(), 5)
        self.assertEqual(len(result["cv_results"]), 10)
        self.assertFalse(result["split"]["has_temporal_overlap"])
        self.assertTrue(
            (
                result["cv_results"]["fit_max_target_timestamp"]
                < result["cv_results"]["validation_min_target_timestamp"]
            ).all()
        )
        self.assertTrue(
            (
                result["cv_results"]["validation_max_target_timestamp"]
                <= result["split"]["train_max_target_timestamp"]
            ).all()
        )
        predictions = result["predictions"]
        self.assertEqual(tuple(predictions.columns), PREDICTION_COLUMNS)
        self.assertEqual(set(predictions["model"]), {"rf", "xgboost"})
        self.assertEqual(set(predictions["split"]), {"test"})
        self.assertEqual(set(predictions["scale"]), {"original"})
        self.assertTrue((predictions["target_timestamp"] > predictions["timestamp"]).all())
        self.assertTrue((predictions["y_true"] >= 0.0).all())
        self.assertTrue(np.isfinite(predictions["y_pred"]).all())
        self.assertTrue((result["metrics"]["n_samples"] > 0).all())
        self.assertEqual(result["candidate_target_windows"], 8 * (240 - 24))
        self.assertEqual(
            result["dropped_target_windows"],
            result["candidate_target_windows"] - result["sequence_count"],
        )
        self.assertGreater(result["elapsed_seconds"], 0.0)
        self.assertGreater(result["masked_train_targets_excluded"], 0)
        self.assertGreater(result["masked_test_targets_included"], 0)
        raw_truth = raw.set_index(["sensor_id", "timestamp"])["pm25"]
        pred_keys = pd.MultiIndex.from_arrays(
            [predictions["sensor_id"], predictions["target_timestamp"]]
        )
        np.testing.assert_allclose(
            predictions["y_true"].to_numpy(dtype=np.float64),
            raw_truth.reindex(pred_keys).to_numpy(dtype=np.float64),
        )
        masked_rows = result["mask"].loc[result["mask"]["artificially_masked"]]
        masked_test_keys = set(
            zip(
                masked_rows["sensor_id"].astype(str),
                masked_rows["timestamp"],
            )
        )
        predicted_keys = set(
            zip(predictions["sensor_id"].astype(str), predictions["target_timestamp"])
        )
        self.assertTrue(masked_test_keys.intersection(predicted_keys))
        self.assertEqual(result["models"]["xgboost"]["cross_validation_folds"], 5)
        self.assertIsNotNone(result["models"]["xgboost"]["early_stopping_split"])

        with tempfile.TemporaryDirectory() as temp_dir:
            output = save_classical_experiment(
                result,
                Path(temp_dir) / "smoke",
                dataset_provenance={"dataset_format": "canonical_12col"},
                is_synthetic=True,
            )
            self.assertTrue((output / "predictions.csv").exists())
            self.assertTrue((output / "metrics.csv").exists())
            self.assertTrue((output / "cv_results.csv").exists())
            self.assertTrue((output / "run_manifest.json").exists())
            manifest = (output / "run_manifest.json").read_text(encoding="utf-8")
            self.assertIn('"n_estimators": 8', manifest)
            self.assertIn('"masked_train_targets_excluded"', manifest)

    def test_kriging_is_overridden_to_timestamp_local_fitting(self) -> None:
        shared = load_config()
        raw = load_processed_data(shared["data"]["synthetic"]["output_path"])
        end = raw["timestamp"].min() + pd.Timedelta(hours=240)
        raw = raw.loc[raw["timestamp"] < end].reset_index(drop=True)
        cfg = load_classical_config()
        cfg["rf"]["params"].update(
            {"n_estimators": 4, "max_depth": 3, "min_samples_leaf": 2, "n_jobs": 1}
        )

        result = run_classical_experiment(
            raw,
            availability=0.6,
            imputation="kriging",
            mask_seed=42,
            run_seed=42,
            models=("rf",),
            config={"classical": cfg},
        )

        self.assertEqual(result["kriging_fit_scope"], "per_timestamp_ols")
        self.assertEqual(
            result["imputation_configuration"]["variogram_fitting"],
            "per_timestamp_ols",
        )
        self.assertEqual(
            result["imputation_diagnostics"]["variogram_fitting"],
            "per_timestamp_ols",
        )
        self.assertFalse(result["split"]["has_temporal_overlap"])

    def test_no_cv_identity_target_keeps_early_stopping_inside_training(self) -> None:
        shared = load_config()
        raw = load_processed_data(shared["data"]["synthetic"]["output_path"])
        end = raw["timestamp"].min() + pd.Timedelta(hours=240)
        raw = raw.loc[raw["timestamp"] < end].reset_index(drop=True)
        cfg = load_classical_config()
        cfg["transform"]["target"] = "identity"
        cfg["rf"]["params"].update(
            {"n_estimators": 4, "max_depth": 3, "min_samples_leaf": 2, "n_jobs": 1}
        )
        cfg["xgboost"]["params"].update(
            {"n_estimators": 4, "max_depth": 3, "n_jobs": 1, "tree_method": "hist"}
        )
        cfg["early_stopping"]["rounds"] = 2

        result = run_classical_experiment(
            raw,
            availability=0.3,
            imputation="none",
            mask_seed=42,
            run_seed=42,
            models=("rf", "xgboost"),
            config={"classical": cfg},
            cross_validate=False,
            allow_missing_features=True,
        )

        self.assertTrue(result["cv_results"].empty)
        self.assertTrue(result["cross_validation_skipped"])
        self.assertFalse(result["log_transform"])
        self.assertEqual(result["configuration"]["transform"]["target"], "identity")
        self.assertTrue(
            (result["predictions"]["y_pred"] >= 0.0).all()
        )
        self.assertEqual(result["models"]["rf"]["cross_validation_folds"], 0)
        self.assertEqual(result["models"]["xgboost"]["cross_validation_folds"], 0)
        early_stopping = result["models"]["xgboost"]["early_stopping_split"]
        self.assertIsNotNone(early_stopping)
        self.assertLessEqual(
            early_stopping["validation_end"],
            result["split"]["train_max_target_timestamp"],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output = save_classical_experiment(
                result,
                Path(temp_dir) / "identity_no_cv",
                dataset_provenance={"dataset_format": "canonical_12col"},
            )
            manifest = (output / "run_manifest.json").read_text(encoding="utf-8")
            self.assertIn('"cross_validation_skipped": true', manifest)
            self.assertIn('"log_transform": false', manifest)


class TestPredictAndReport(unittest.TestCase):
    def test_predict_model_returns_raw_output_as_array(self) -> None:
        class Stub:
            def predict(self, X):
                return [1, 2]

        out = predict_model(Stub(), np.zeros((2, 1)))
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_array_equal(out, [1.0, 2.0])
        self.assertIn("xgboost", software_versions())

    def test_per_sensor_metrics_keeps_sensors_separate(self) -> None:
        from scripts.report_classical_results import per_sensor_metrics

        table = per_sensor_metrics(
            pd.DataFrame(
                {
                    "model": ["rf"] * 4,
                    "sensor_id": ["a", "a", "b", "b"],
                    "y_true": [1.0, 3.0, 1.0, 3.0],
                    "y_pred": [1.0, 3.0, 2.0, 2.0],
                }
            )
        ).set_index("sensor_id")
        self.assertEqual(table.loc["a", "RMSE"], 0.0)
        self.assertEqual(table.loc["b", "RMSE"], 1.0)
        self.assertEqual(table.loc["b", "R2"], 0.0)


if __name__ == "__main__":
    unittest.main()
