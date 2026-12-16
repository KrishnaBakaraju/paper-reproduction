"""Unit and synthetic integration tests for Member 4 (CNN, BiLSTM, LSTM-AM)."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from src.common.config import load_config
from src.common.schema import load_processed_data
from src.common.seeds import set_global_seed
from src.experiments.protocol import PREDICTION_COLUMNS, split_chronological
from src.missingness.masks import generate_missing_mask
from src.models.cnn import build_cnn
from src.models.dl_utils import predict_dl_model, run_dl_condition, train_pytorch_regressor
from src.models.lstm import build_lstm
from src.models.lstm_attention import build_lstm_attention


def _fast_dl_config() -> dict:
    cfg = copy.deepcopy(load_config())
    for name in ("cnn", "lstm", "lstm_am"):
        cfg["models"][name]["max_epochs"] = 3
        cfg["models"][name]["early_stopping_patience"] = 2
        cfg["models"][name]["batch_size"] = 16
    return cfg


class TestDeepLearningModels(unittest.TestCase):
    def test_architectures_forward_and_backward_shapes(self) -> None:
        cfg = _fast_dl_config()
        x = torch.randn(4, 24, 8)
        y = torch.randn(4, 1)

        cnn = build_cnn((24, 8), cfg)
        lstm = build_lstm((24, 8), cfg)
        am_t7 = build_lstm_attention((24, 8), cfg)

        cfg_alt = copy.deepcopy(cfg)
        cfg_alt["models"]["lstm_am"]["variant"] = "post_bilstm32"
        am_alt = build_lstm_attention((24, 8), cfg_alt)

        for model in (cnn, lstm, am_t7, am_alt):
            out = model(x)
            self.assertEqual(out.shape, (4, 1))
            loss = ((out - y) ** 2).mean()
            loss.backward()

        self.assertGreater(float(lstm.l2_penalty().item()), 0.0)

    def test_pytorch_trainer_and_reproducibility(self) -> None:
        cfg = _fast_dl_config()
        rng = np.random.default_rng(42)
        X_tr = rng.normal(size=(40, 24, 8)).astype(np.float32)
        y_tr = rng.normal(size=(40,)).astype(np.float32)
        X_va = rng.normal(size=(12, 24, 8)).astype(np.float32)
        y_va = rng.normal(size=(12,)).astype(np.float32)

        set_global_seed(42)
        m1, meta1 = train_pytorch_regressor(
            build_cnn((24, 8), cfg),
            X_tr,
            y_tr,
            X_va,
            y_va,
            learning_rate=1e-4,
            batch_size=16,
            max_epochs=3,
            patience=2,
            seed=42,
            config=cfg,
        )
        set_global_seed(42)
        m2, _ = train_pytorch_regressor(
            build_cnn((24, 8), cfg),
            X_tr,
            y_tr,
            X_va,
            y_va,
            learning_rate=1e-4,
            batch_size=16,
            max_epochs=3,
            patience=2,
            seed=42,
            config=cfg,
        )
        self.assertGreaterEqual(meta1["epochs_ran"], 1)
        np.testing.assert_allclose(
            predict_dl_model(m1, X_va),
            predict_dl_model(m2, X_va),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_synthetic_smoke_cnn_bilstm_lstm_am_with_shared_protocol(self) -> None:
        cfg = _fast_dl_config()
        syn = load_processed_data("data/synthetic/synthetic_pm25_90d.csv", timezone=cfg["data"]["timezone"], stage="raw")
        syn_sub = syn[syn["sensor_id"].isin(["PA_SYN_01", "PA_SYN_02"])].reset_index(drop=True)
        splits = split_chronological(syn_sub, cfg)
        mask = generate_missing_mask(syn_sub, availability=0.9, seed=42, config=cfg)

        specs = [
            ("cnn", build_cnn, None),
            ("lstm", build_lstm, lambda m: m.l2_penalty()),
            ("lstm_am", build_lstm_attention, None),
        ]
        for model_name, build_fn, l2_fn in specs:
            preds_df, metrics_df, train_meta = run_dl_condition(
                syn_sub,
                mask,
                model_name=model_name,
                build_fn=build_fn,
                imputation_method="mean",
                availability=0.9,
                config=cfg,
                seed=42,
                split_series=splits,
                l2_fn=l2_fn,
            )
            self.assertEqual(tuple(preds_df.columns), PREDICTION_COLUMNS)
            self.assertGreater(len(preds_df), 0)
            self.assertGreater(int(metrics_df.loc[0, "n_samples"]), 0)
            self.assertLessEqual(int(metrics_df.loc[0, "n_samples"]), len(preds_df))
            self.assertTrue(np.isfinite(float(metrics_df.loc[0, "RMSE"])))
            self.assertIn("device", train_meta)

        # Verify log_duan transform round-trip on CNN
        preds_log, _, meta_log = run_dl_condition(
            syn_sub,
            mask,
            model_name="cnn",
            build_fn=build_cnn,
            imputation_method="mean",
            availability=0.9,
            config=cfg,
            seed=42,
            split_series=splits,
            scale="log_duan",
        )
        self.assertIn("duan_smearing_factor", meta_log)
        self.assertEqual(preds_log["scale"].unique().tolist(), ["original"])
