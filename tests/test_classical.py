"""Unit and synthetic integration tests for Member 3 (Random Forest & XGBoost)."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import load_processed_data
from src.experiments.protocol import PREDICTION_COLUMNS, build_ml_features, split_chronological
from src.missingness.masks import generate_missing_mask
from src.models.classical import predict_model, run_classical_condition, train_rf, train_xgboost


def _fast_classical_config() -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["protocol"]["split"]["cv_folds"] = 3
    cfg["models"]["rf"]["param_grid"] = {
        "n_estimators": [10, 20],
        "max_depth": [5],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
    }
    cfg["models"]["xgboost"]["search_mode"] = "exhaustive"
    cfg["models"]["xgboost"]["early_stopping_rounds"] = 5
    cfg["models"]["xgboost"]["param_grid"] = {
        "n_estimators": [20],
        "learning_rate": [0.1],
        "max_depth": [3],
        "subsample": [0.8],
        "colsample_bytree": [1.0],
        "gamma": [0],
        "reg_lambda": [1],
    }
    return cfg


class TestClassicalModels(unittest.TestCase):
    def test_train_rf_and_xgboost_and_predict_model(self) -> None:
        cfg = _fast_classical_config()
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(80, 6)), columns=[f"f{i}" for i in range(6)])
        y = pd.Series(2.0 * X["f0"] - 0.5 * X["f1"] + rng.normal(scale=0.1, size=80))

        rf_model, rf_meta = train_rf(X, y, cfg)
        self.assertEqual(rf_meta["model"], "rf")
        self.assertIn("n_estimators", rf_meta["best_params"])
        rf_preds = predict_model(rf_model, X.iloc[:10])
        self.assertEqual(rf_preds.shape, (10,))
        self.assertTrue(np.isfinite(rf_preds).all())

        xgb_model, xgb_meta = train_xgboost(X, y, cfg)
        self.assertEqual(xgb_meta["model"], "xgboost")
        self.assertEqual(xgb_meta["early_stopping_rounds"], 5)
        xgb_preds = predict_model((xgb_model, xgb_meta), X.iloc[:10])
        self.assertEqual(xgb_preds.shape, (10,))
        self.assertTrue(np.isfinite(xgb_preds).all())

    def test_synthetic_smoke_rf_and_xgboost_with_shared_protocol(self) -> None:
        cfg = _fast_classical_config()
        syn = load_processed_data("data/synthetic/synthetic_pm25_90d.csv", timezone=cfg["data"]["timezone"], stage="raw")
        # Use 2 sensors for fast smoke execution
        syn_sub = syn[syn["sensor_id"].isin(["PA_SYN_01", "PA_SYN_02"])].reset_index(drop=True)
        splits = split_chronological(syn_sub, cfg)
        mask = generate_missing_mask(syn_sub, availability=0.9, seed=42, config=cfg)

        for model_name in ("rf", "xgboost"):
            for imp in ("mean", "knn"):
                preds_df, metrics_df, meta = run_classical_condition(
                    syn_sub,
                    mask,
                    model_name=model_name,
                    imputation_method=imp,
                    availability=0.9,
                    config=cfg,
                    seed=42,
                    split_series=splits,
                )
                self.assertEqual(tuple(preds_df.columns), PREDICTION_COLUMNS)
                self.assertGreater(len(preds_df), 0)
                self.assertGreater(int(metrics_df.loc[0, "n_samples"]), 0)
                self.assertLessEqual(int(metrics_df.loc[0, "n_samples"]), len(preds_df))
                self.assertTrue(np.isfinite(float(metrics_df.loc[0, "RMSE"])))

        # Verify log_duan target transform runs and outputs original-scale predictions
        preds_log, metrics_log, meta_log = run_classical_condition(
            syn_sub,
            mask,
            model_name="rf",
            imputation_method="mean",
            availability=0.9,
            config=cfg,
            seed=42,
            split_series=splits,
            scale="log_duan",
        )
        self.assertIn("duan_smearing_factor", meta_log)
        self.assertEqual(preds_log["scale"].unique().tolist(), ["original"])
        self.assertGreater(len(preds_log), 0)

    def test_rf_reproducibility_with_same_seed(self) -> None:
        cfg = _fast_classical_config()
        syn = load_processed_data("data/synthetic/synthetic_pm25_90d.csv", timezone=cfg["data"]["timezone"], stage="raw")
        syn_sub = syn[syn["sensor_id"].isin(["PA_SYN_01", "PA_SYN_02"])].reset_index(drop=True)
        X, y = build_ml_features(syn_sub, cfg)
        cut = len(X) // 2
        m1, _ = train_rf(X.iloc[:cut], y.iloc[:cut], cfg)
        m2, _ = train_rf(X.iloc[:cut], y.iloc[:cut], cfg)
        np.testing.assert_allclose(predict_model(m1, X.iloc[cut : cut + 20]), predict_model(m2, X.iloc[cut : cut + 20]))
