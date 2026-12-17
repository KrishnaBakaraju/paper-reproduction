"""Unit and integration tests for Member 4 sequence builder (src/models/sequences.py)."""

from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf

from src.common.config import ConfigError, get_project_root, load_config, load_yaml
from src.common.schema import (
    CANONICAL_COLUMNS,
    SchemaValidationError,
    load_processed_data,
    validate_processed_data,
)
from src.missingness.imputation import impute_pm25
from src.missingness.masks import MaskValidationError, apply_missing_mask, generate_missing_mask
from src.models.cnn import build_cnn
from src.models.data_adapter import (
    DEFAULT_CHANNEL_RULE,
    adapt_wide_pm25_to_canonical,
    load_canonical_or_wide_dataset,
)
from src.models.lstm import build_lstm
from src.models.lstm_attention import build_lstm_attention
from src.models.runner import (
    _atomic_write_csv,
    _keys_equal,
    audit_imputation_leakage,
    build_eligible_target_timestamps,
    compute_per_sensor_split_diagnostics,
    load_experiment_config,
    resolve_mask_seed,
    resolve_run_seeds,
    run_dl_experiment_cell,
    run_dl_experiment_matrix,
)
from src.models.sequences import (
    DEFAULT_SEQUENCE_FEATURES,
    METADATA_COLUMNS,
    WATERFALL_DROP_PRECEDENCE,
    build_sequences,
    summarize_sequence_retention,
)
from scripts.run_dl_experiments import build_arg_parser, main as cli_main
from src.models.training import (
    PREDICTION_COLUMNS,
    _resolve_seed,
    align_predictions_by_key,
    assign_chronological_splits,
    audit_split_temporal_separation,
    compute_duan_smearing_factor,
    fit_feature_scaler,
    fit_target_transformer,
    format_predictions,
    inverse_transform_target,
    predict_model,
    predict_original_units,
    set_duan_smearing_factor,
    train_deep_learning_model,
    transform_features,
    transform_target,
)


def _make_panel(
    *,
    n_hours: int = 30,
    sensors: tuple[str, ...] = ("S1",),
    start: str = "2023-06-01T00:00:00Z",
) -> pd.DataFrame:
    """Create a deterministic valid canonical DataFrame for sequence builder tests."""
    timestamps = pd.date_range(start=start, periods=n_hours, freq="1h")
    rows: list[dict[str, object]] = []
    for s_idx, sid in enumerate(sensors):
        base = 10.0 * (s_idx + 1)
        for h_idx, ts in enumerate(timestamps):
            rows.append(
                {
                    "timestamp": ts,
                    "sensor_id": sid,
                    "aqms_id": f"A{s_idx + 1}",
                    "pm25": base + float(h_idx),
                    "temperature_c": 15.0 + 0.1 * h_idx + s_idx,
                    "relative_humidity_pct": 50.0 + 0.2 * h_idx,
                    "wind_speed_mps": 3.0 + 0.05 * h_idx,
                    "wind_direction_deg": (180.0 + h_idx) % 360.0,
                    "latitude": 53.50 + 0.01 * s_idx,
                    "longitude": -113.50 - 0.01 * s_idx,
                    "altitude_m": 660.0 + s_idx,
                    "pm25_observed": True,
                }
            )
    df = pd.DataFrame(rows, columns=list(CANONICAL_COLUMNS))
    df["sensor_id"] = df["sensor_id"].astype("string")
    df["aqms_id"] = df["aqms_id"].astype("string")
    df["pm25_observed"] = df["pm25_observed"].astype(bool)
    validate_processed_data(df, stage="raw")
    return df


class TestBuildSequences(unittest.TestCase):
    """Tests covering causal windowing, continuity, NaNs, masking, and alignment."""

    def test_valid_24h_lookback_and_1h_horizon_shapes_and_values(self) -> None:
        df = _make_panel(n_hours=28, sensors=("S1",))
        # Shuffle rows to ensure build_sequences sorts chronologically per sensor
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        X, y, meta = build_sequences(shuffled, lookback=24, horizon=1)

        # 28 hours with lookback=24, horizon=1 -> 28 - 24 - 1 + 1 = 4 windows
        self.assertEqual(X.shape, (4, 24, 8))
        self.assertEqual(y.shape, (4,))
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(tuple(meta.columns), METADATA_COLUMNS)
        self.assertEqual(len(meta), 4)

        # Window 0: hours 0..23 -> target hour 24 (pm25 = 10 + 24 = 34.0)
        np.testing.assert_allclose(X[0, :, 0], np.arange(10.0, 34.0, dtype=np.float32))
        self.assertAlmostEqual(float(y[0]), 34.0, places=5)
        self.assertAlmostEqual(float(y[3]), 37.0, places=5)

        t0 = pd.Timestamp("2023-06-01T00:00:00Z")
        self.assertEqual(meta["window_start_timestamp"].iloc[0], t0)
        self.assertEqual(meta["timestamp"].iloc[0], t0 + pd.Timedelta(hours=23))
        self.assertEqual(meta["target_timestamp"].iloc[0], t0 + pd.Timedelta(hours=24))
        self.assertTrue(bool(meta["pm25_observed"].all()))

        # Verify multi-hour horizon shifts target_timestamp accurately
        X_h3, y_h3, meta_h3 = build_sequences(df, lookback=24, horizon=3)
        self.assertEqual(X_h3.shape, (2, 24, 8))
        self.assertAlmostEqual(float(y_h3[0]), 36.0, places=5)
        self.assertEqual(
            meta_h3["target_timestamp"].iloc[0],
            meta_h3["timestamp"].iloc[0] + pd.Timedelta(hours=3),
        )

    def test_multiple_sensors_have_no_cross_sensor_windows(self) -> None:
        df = _make_panel(n_hours=26, sensors=("S_B", "S_A"))
        X, y, meta = build_sequences(df, lookback=24, horizon=1)

        # 26 hours -> 2 windows per sensor = 4 total, ordered deterministically by sensor_id
        self.assertEqual(X.shape, (4, 24, 8))
        self.assertEqual(meta["sensor_id"].tolist(), ["S_A", "S_A", "S_B", "S_B"])

        # S_B was inserted first with base=10, S_A inserted second with base=20
        np.testing.assert_allclose(X[0, :, 0], np.arange(20.0, 44.0, dtype=np.float32))
        np.testing.assert_allclose(X[2, :, 0], np.arange(10.0, 34.0, dtype=np.float32))
        self.assertAlmostEqual(float(y[0]), 44.0, places=5)
        self.assertAlmostEqual(float(y[2]), 34.0, places=5)

    def test_missing_timestamps_and_dropped_rows_never_bridge(self) -> None:
        df = _make_panel(n_hours=52, sensors=("S1",))
        # Drop hour 25 to create a gap splitting [0..24] and [26..51]
        gap_ts = pd.Timestamp("2023-06-01T00:00:00Z") + pd.Timedelta(hours=25)
        df_gapped = df[df["timestamp"] != gap_ts].copy()

        X, y, meta = build_sequences(df_gapped, lookback=24, horizon=1)
        # Left segment [0..24] (25h) -> 1 window (target=hour 24)
        # Right segment [26..51] (26h) -> 2 windows (targets=hour 50, 51)
        self.assertEqual(X.shape[0], 3)
        self.assertEqual(
            meta["target_timestamp"].tolist(),
            [
                pd.Timestamp("2023-06-01T00:00:00Z") + pd.Timedelta(hours=24),
                pd.Timestamp("2023-06-01T00:00:00Z") + pd.Timedelta(hours=50),
                pd.Timestamp("2023-06-01T00:00:00Z") + pd.Timedelta(hours=51),
            ],
        )

        # Verify no-imputation baseline: drop_missing_pm25_rows vs keep_na yield identical sequences
        cfg_drop = load_config()
        cfg_drop["missingness"]["imputation"]["none"]["deletion_policy"] = "drop_missing_pm25_rows"
        cfg_keep = load_config()
        cfg_keep["missingness"]["imputation"]["none"]["deletion_policy"] = "keep_na"

        masked = df.copy()
        masked.loc[masked["timestamp"] == gap_ts, "pm25"] = np.nan
        df_none_drop = impute_pm25(masked, "none", cfg_drop)
        df_none_keep = impute_pm25(masked, "none", cfg_keep)

        X_drop, y_drop, meta_drop = build_sequences(df_none_drop, lookback=24, horizon=1)
        X_keep, y_keep, meta_keep = build_sequences(df_none_keep, lookback=24, horizon=1)

        np.testing.assert_array_equal(X_drop, X_keep)
        np.testing.assert_array_equal(y_drop, y_keep)
        pd.testing.assert_frame_equal(meta_drop, meta_keep)

    def test_residual_pm25_and_meteorology_nan_handling(self) -> None:
        df = _make_panel(n_hours=28, sensors=("S1",))

        # Residual pm25 NaN at hour 10 blocks all 4 windows [0..23]..[3..26]
        df_pm_nan = df.copy()
        df_pm_nan.loc[10, "pm25"] = np.nan
        X_pm, y_pm, meta_pm = build_sequences(df_pm_nan, lookback=24, horizon=1)
        self.assertEqual(X_pm.shape, (0, 24, 8))
        self.assertEqual(y_pm.shape, (0,))
        self.assertTrue(meta_pm.empty)

        # Meteorology NaN at hour 5: default 'drop' drops windows 0..3
        df_met_nan = df.copy()
        df_met_nan.loc[5, "wind_speed_mps"] = np.nan
        X_drop, _, _ = build_sequences(df_met_nan, lookback=24, horizon=1)
        self.assertEqual(X_drop.shape[0], 0)

        # With met_nan_policy='ffill', hour 5 takes hour 4's wind_speed_mps causally
        X_ffill, y_ffill, meta_ffill = build_sequences(
            df_met_nan,
            lookback=24,
            horizon=1,
            config={"models": {"sequence": {"met_nan_policy": "ffill"}}},
        )
        self.assertEqual(X_ffill.shape, (4, 24, 8))
        self.assertEqual(len(y_ffill), 4)
        self.assertEqual(len(meta_ffill), 4)
        wind_col_idx = DEFAULT_SEQUENCE_FEATURES.index("wind_speed_mps")
        self.assertAlmostEqual(
            float(X_ffill[0, 5, wind_col_idx]),
            float(df.loc[4, "wind_speed_mps"]),
            places=5,
        )

        # Leading meteorology NaN at hour 0 cannot be forward-filled, so window 0 is dropped
        df_lead_nan = df.copy()
        df_lead_nan.loc[0, "temperature_c"] = np.nan
        X_lead, _, meta_lead = build_sequences(
            df_lead_nan,
            lookback=24,
            horizon=1,
            config={"models": {"sequence": {"met_nan_policy": "ffill"}}},
        )
        self.assertEqual(X_lead.shape[0], 3)
        self.assertEqual(
            meta_lead["window_start_timestamp"].iloc[0],
            pd.Timestamp("2023-06-01T01:00:00Z"),
        )

        with self.assertRaises(ValueError):
            build_sequences(
                df,
                lookback=24,
                horizon=1,
                config={"models": {"sequence": {"met_nan_policy": "invalid_policy"}}},
            )

    def test_originally_unobserved_targets_rejected_even_after_imputation(self) -> None:
        # 2 sensors x 26 hours; S1 hour 24 is originally unobserved (pm25_observed=False)
        df = _make_panel(n_hours=26, sensors=("S1", "S2"))
        s1_h24 = (df["sensor_id"] == "S1") & (
            df["timestamp"] == pd.Timestamp("2023-06-02T00:00:00Z")
        )
        df.loc[s1_h24, "pm25"] = np.nan
        df.loc[s1_h24, "pm25_observed"] = False

        cfg = load_config()
        imputed = impute_pm25(df, "mean", cfg)
        # Mean imputer filled S1 hour 24 using S2, while keeping pm25_observed == False
        self.assertTrue(pd.notna(imputed.loc[s1_h24, "pm25"].iloc[0]))
        self.assertFalse(bool(imputed.loc[s1_h24, "pm25_observed"].iloc[0]))

        X, y, meta = build_sequences(imputed, lookback=24, horizon=1)
        # S1 window 0 (target hour 24) must be excluded; S1 window 1 (target hour 25) is kept
        # Note: S1 window 1 CAN use imputed hour 24 as historical input, and its target hour 25 is observed.
        s1_targets = meta.loc[meta["sensor_id"] == "S1", "target_timestamp"].tolist()
        self.assertEqual(s1_targets, [pd.Timestamp("2023-06-02T01:00:00Z")])
        self.assertTrue(bool(meta["pm25_observed"].all()))
        self.assertEqual(X.shape[0], len(y))

    def test_artificially_masked_targets_rejected_and_invalid_masks_fail(self) -> None:
        cfg = load_config()
        raw_df = _make_panel(n_hours=28, sensors=("S1", "S2"))
        mask = generate_missing_mask(raw_df, availability=0.9, seed=42, config=cfg)

        # Force deterministic artificial mask on S1 hour 25 only
        mask["artificially_masked"] = False
        s1_h25 = (mask["sensor_id"] == "S1") & (
            mask["timestamp"] == pd.Timestamp("2023-06-02T01:00:00Z")
        )
        mask.loc[s1_h25, "artificially_masked"] = True

        masked_df = apply_missing_mask(raw_df, mask)
        imputed_df = impute_pm25(masked_df, "mean", cfg)

        # Without mask, imputed S1 hour 25 has pm25_observed=True and would slip in as target
        _, _, meta_no_mask = build_sequences(imputed_df, lookback=24, horizon=1)
        s1_targets_unfiltered = meta_no_mask.loc[
            meta_no_mask["sensor_id"] == "S1", "target_timestamp"
        ].tolist()
        self.assertIn(pd.Timestamp("2023-06-02T01:00:00Z"), s1_targets_unfiltered)

        # With mask, artificially masked S1 hour 25 is strictly excluded as target
        _, _, meta_with_mask = build_sequences(
            imputed_df, lookback=24, horizon=1, mask=mask
        )
        s1_targets_filtered = meta_with_mask.loc[
            meta_with_mask["sensor_id"] == "S1", "target_timestamp"
        ].tolist()
        self.assertNotIn(pd.Timestamp("2023-06-02T01:00:00Z"), s1_targets_filtered)

        # Subset df after 'none' deletion must still align safely with original mask
        none_df = impute_pm25(masked_df, "none", cfg)
        _, _, meta_none = build_sequences(none_df, lookback=24, horizon=1, mask=mask)
        self.assertNotIn(
            pd.Timestamp("2023-06-02T01:00:00Z"),
            meta_none.loc[meta_none["sensor_id"] == "S1", "target_timestamp"].tolist(),
        )

        # Misaligned / invalid masks must be rejected loudly
        bad_idx_mask = mask.copy()
        bad_idx_mask.index = bad_idx_mask.index + 1
        with self.assertRaises(MaskValidationError):
            build_sequences(imputed_df, lookback=24, horizon=1, mask=bad_idx_mask)

        bad_sid_mask = mask.copy()
        bad_sid_mask.iloc[0, bad_sid_mask.columns.get_loc("sensor_id")] = "WRONG"
        with self.assertRaises(MaskValidationError):
            build_sequences(imputed_df, lookback=24, horizon=1, mask=bad_sid_mask)

        short_mask = mask.iloc[:-1].copy()
        with self.assertRaises(MaskValidationError):
            build_sequences(imputed_df, lookback=24, horizon=1, mask=short_mask)

        missing_key_mask = mask.loc[~s1_h25].copy()
        # Drop an earlier row from none_df? No, pass full imputed_df -> fails len check;
        # pass none_df where a retained row was removed from mask -> fails key check
        retained_row = (none_df["sensor_id"] == "S1") & (
            none_df["timestamp"] == pd.Timestamp("2023-06-01T00:00:00Z")
        )
        missing_retained_mask = mask.loc[
            ~((mask["sensor_id"] == "S1") & (mask["timestamp"] == pd.Timestamp("2023-06-01T00:00:00Z")))
        ].copy()
        self.assertTrue(retained_row.any())
        with self.assertRaises(MaskValidationError):
            build_sequences(none_df, lookback=24, horizon=1, mask=missing_retained_mask)

    def test_no_future_data_leakage_and_input_immutability(self) -> None:
        df = _make_panel(n_hours=36, sensors=("S1",))
        cutoff = pd.Timestamp("2023-06-02T04:00:00Z")

        df_snapshot = df.copy(deep=True)
        cfg = load_config()
        mask = generate_missing_mask(df, availability=0.9, seed=42, config=cfg)
        mask_snapshot = mask.copy(deep=True)

        X_orig, y_orig, meta_orig = build_sequences(df, lookback=24, horizon=1, mask=mask)
        pd.testing.assert_frame_equal(df, df_snapshot)
        pd.testing.assert_frame_equal(mask, mask_snapshot)

        # Mutate all future observations at >= cutoff
        df_future = df.copy(deep=True)
        future_rows = df_future["timestamp"] >= cutoff
        df_future.loc[future_rows, "pm25"] = 9999.0
        df_future.loc[future_rows, "temperature_c"] = -99.0
        df_future.loc[future_rows, "wind_speed_mps"] = 50.0

        X_fut, y_fut, meta_fut = build_sequences(df_future, lookback=24, horizon=1, mask=mask)

        early_orig = (meta_orig["target_timestamp"] < cutoff).to_numpy()
        early_fut = (meta_fut["target_timestamp"] < cutoff).to_numpy()
        self.assertTrue(early_orig.any())

        np.testing.assert_array_equal(X_orig[early_orig], X_fut[early_fut])
        np.testing.assert_array_equal(y_orig[early_orig], y_fut[early_fut])
        pd.testing.assert_frame_equal(
            meta_orig.loc[early_orig].reset_index(drop=True),
            meta_fut.loc[early_fut].reset_index(drop=True),
        )
        # Strictly causal timestamps for all rows
        self.assertTrue((meta_orig["timestamp"] < meta_orig["target_timestamp"]).all())

    def test_empty_input_and_no_valid_window_edge_cases(self) -> None:
        df = _make_panel(n_hours=24, sensors=("S1",))
        # Exactly 24 rows cannot form a 24h window + 1h target
        X_short, y_short, meta_short = build_sequences(df, lookback=24, horizon=1)
        self.assertEqual(X_short.shape, (0, 24, 8))
        self.assertEqual(y_short.shape, (0,))
        self.assertEqual(X_short.dtype, np.float32)
        self.assertEqual(y_short.dtype, np.float32)
        self.assertEqual(tuple(meta_short.columns), METADATA_COLUMNS)
        self.assertTrue(meta_short.empty)

        # Empty DataFrame preserving canonical dtypes
        empty_df = df.iloc[0:0].copy()
        X_emp, y_emp, meta_emp = build_sequences(empty_df, lookback=24, horizon=1)
        self.assertEqual(X_emp.shape, (0, 24, 8))
        self.assertEqual(y_emp.shape, (0,))
        self.assertEqual(tuple(meta_emp.columns), METADATA_COLUMNS)
        self.assertEqual(meta_emp["timestamp"].dtype, df["timestamp"].dtype)
        self.assertTrue(pd.api.types.is_string_dtype(meta_emp["sensor_id"]))
        self.assertTrue(pd.api.types.is_bool_dtype(meta_emp["pm25_observed"]))

        # Invalid schema or invalid lookback/horizon rejected
        with self.assertRaises(ValueError):
            build_sequences(df, lookback=0, horizon=1)
        with self.assertRaises(ValueError):
            build_sequences(df, lookback=24, horizon=0)
        with self.assertRaises(SchemaValidationError):
            build_sequences(df.drop(columns=["pm25"]), lookback=24, horizon=1)

    def test_synthetic_dataset_integration_across_imputation_methods(self) -> None:
        cfg = load_config()
        raw_df = load_processed_data(
            cfg["data"]["synthetic"]["output_path"],
            timezone=cfg["data"]["timezone"],
            stage="raw",
        )
        mask = generate_missing_mask(raw_df, availability=0.9, seed=42, config=cfg)
        masked_df = apply_missing_mask(raw_df, mask)

        for method in ("none", "mean", "knn", "kriging"):
            imp_df = impute_pm25(masked_df, method, cfg)
            X, y, meta = build_sequences(imp_df, lookback=24, horizon=1, config=cfg, mask=mask)
            self.assertEqual(X.ndim, 3)
            self.assertEqual(X.shape[1:], (24, 8))
            self.assertEqual(X.dtype, np.float32)
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(len(X), len(y))
            self.assertEqual(len(X), len(meta))
            self.assertTrue(np.isfinite(X).all())
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(bool(meta["pm25_observed"].all()))

            # Align target timestamps back to mask to confirm no artificially masked target slipped in
            merged = meta.merge(
                mask[["sensor_id", "timestamp", "artificially_masked"]],
                left_on=["sensor_id", "target_timestamp"],
                right_on=["sensor_id", "timestamp"],
                how="left",
            )
            self.assertFalse(merged["artificially_masked"].any())


class TestDeepLearningArchitectures(unittest.TestCase):
    """Tests for CNN, BiLSTM-based LSTM, and LSTM-AM model builders."""

    def tearDown(self) -> None:
        tf.keras.backend.clear_session()

    def test_cnn_architecture_defaults(self) -> None:
        model = build_cnn((24, 8))

        conv = model.get_layer("conv1d")
        self.assertIsInstance(conv, tf.keras.layers.Conv1D)
        self.assertEqual(conv.filters, 64)
        self.assertEqual(conv.kernel_size, (5,))
        self.assertEqual(conv.activation.__name__, "relu")

        pool = model.get_layer("max_pooling1d")
        self.assertIsInstance(pool, tf.keras.layers.MaxPooling1D)
        self.assertEqual(pool.pool_size, (2,))

        dropout = model.get_layer("dropout")
        self.assertIsInstance(dropout, tf.keras.layers.Dropout)
        self.assertAlmostEqual(float(dropout.rate), 0.3, places=6)

        flatten = model.get_layer("flatten")
        self.assertIsInstance(flatten, tf.keras.layers.Flatten)

        dense_hidden = model.get_layer("dense_hidden")
        self.assertIsInstance(dense_hidden, tf.keras.layers.Dense)
        self.assertEqual(dense_hidden.units, 32)
        self.assertEqual(dense_hidden.activation.__name__, "relu")

        output = model.get_layer("pm25_output")
        self.assertIsInstance(output, tf.keras.layers.Dense)
        self.assertEqual(output.units, 1)

        self.assertIsInstance(model.optimizer, tf.keras.optimizers.Adam)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 0.0001, places=7)

    def test_lstm_architecture_defaults(self) -> None:
        model = build_lstm((24, 8))

        bilstm_1 = model.get_layer("bilstm_1")
        self.assertIsInstance(bilstm_1, tf.keras.layers.Bidirectional)
        self.assertIsInstance(bilstm_1.forward_layer, tf.keras.layers.LSTM)
        self.assertEqual(bilstm_1.forward_layer.units, 64)
        self.assertTrue(bilstm_1.forward_layer.return_sequences)

        dropout_1 = model.get_layer("dropout_1")
        self.assertIsInstance(dropout_1, tf.keras.layers.Dropout)
        self.assertAlmostEqual(float(dropout_1.rate), 0.3, places=6)

        bilstm_2 = model.get_layer("bilstm_2")
        self.assertIsInstance(bilstm_2, tf.keras.layers.Bidirectional)
        self.assertIsInstance(bilstm_2.forward_layer, tf.keras.layers.LSTM)
        self.assertEqual(bilstm_2.forward_layer.units, 32)
        self.assertFalse(bilstm_2.forward_layer.return_sequences)

        dropout_2 = model.get_layer("dropout_2")
        self.assertIsInstance(dropout_2, tf.keras.layers.Dropout)
        self.assertAlmostEqual(float(dropout_2.rate), 0.3, places=6)

        output = model.get_layer("pm25_output")
        self.assertIsInstance(output, tf.keras.layers.Dense)
        self.assertEqual(output.units, 1)
        self.assertIsInstance(output.kernel_regularizer, tf.keras.regularizers.L2)
        self.assertAlmostEqual(float(output.kernel_regularizer.l2), 0.01, places=6)

        self.assertIsInstance(model.optimizer, tf.keras.optimizers.Adam)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 0.001, places=7)

    def test_lstm_am_architecture_defaults_and_temporal_projection(self) -> None:
        model = build_lstm_attention((24, 8))

        bilstm_1 = model.get_layer("bilstm_1")
        self.assertIsInstance(bilstm_1, tf.keras.layers.Bidirectional)
        self.assertIsInstance(bilstm_1.forward_layer, tf.keras.layers.LSTM)
        self.assertEqual(bilstm_1.forward_layer.units, 64)
        self.assertTrue(bilstm_1.forward_layer.return_sequences)

        attention = model.get_layer("attention")
        self.assertIsInstance(attention, tf.keras.layers.Attention)
        self.assertEqual(tuple(attention.output_shape), (None, 24, 128))

        proj = model.get_layer("project_to_64")
        self.assertIsInstance(proj, tf.keras.layers.Dense)
        self.assertEqual(proj.units, 64)
        self.assertEqual(tuple(proj.output_shape), (None, 24, 64))

        bilstm_2 = model.get_layer("bilstm_2")
        self.assertIsInstance(bilstm_2, tf.keras.layers.Bidirectional)
        self.assertIsInstance(bilstm_2.forward_layer, tf.keras.layers.LSTM)
        self.assertEqual(bilstm_2.forward_layer.units, 32)
        self.assertFalse(bilstm_2.forward_layer.return_sequences)
        self.assertEqual(tuple(bilstm_2.output_shape), (None, 64))

        dropout = model.get_layer("dropout")
        self.assertIsInstance(dropout, tf.keras.layers.Dropout)
        self.assertAlmostEqual(float(dropout.rate), 0.3, places=6)

        output = model.get_layer("pm25_output")
        self.assertIsInstance(output, tf.keras.layers.Dense)
        self.assertEqual(output.units, 1)

        self.assertIsInstance(model.optimizer, tf.keras.optimizers.Adam)
        self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 0.001, places=7)

    def test_all_models_forward_pass_shapes_and_finite_predictions(self) -> None:
        rng = np.random.default_rng(42)
        batch_x = rng.normal(size=(5, 24, 8)).astype(np.float32)

        for builder in (build_cnn, build_lstm, build_lstm_attention):
            model = builder((24, 8))
            preds = model(batch_x, training=False).numpy()
            self.assertEqual(preds.shape, (5, 1))
            self.assertTrue(np.isfinite(preds).all())

        # Verify intermediate tensor shapes during forward pass for LSTM-AM
        lstm_am = build_lstm_attention((24, 8))
        probe = tf.keras.Model(
            inputs=lstm_am.input,
            outputs=[
                lstm_am.get_layer("attention").output,
                lstm_am.get_layer("project_to_64").output,
                lstm_am.get_layer("bilstm_2").output,
                lstm_am.output,
            ],
        )
        att_out, proj_out, bilstm2_out, final_out = [
            t.numpy() for t in probe(batch_x, training=False)
        ]
        self.assertEqual(att_out.shape, (5, 24, 128))
        self.assertEqual(proj_out.shape, (5, 24, 64))
        self.assertEqual(bilstm2_out.shape, (5, 64))
        self.assertEqual(final_out.shape, (5, 1))
        self.assertTrue(np.isfinite(final_out).all())

    def test_yaml_defaults_loaded_and_caller_overrides_applied(self) -> None:
        yaml_cfg = load_yaml(get_project_root() / "configs" / "models.yaml")
        models_cfg = yaml_cfg["models"]

        self.assertEqual(models_cfg["cnn"]["batch_size"], 64)
        self.assertEqual(models_cfg["cnn"]["epochs"], 200)
        self.assertEqual(models_cfg["cnn"]["early_stopping_patience"], 10)
        self.assertEqual(models_cfg["lstm"]["batch_size"], 16)
        self.assertEqual(models_cfg["lstm_am"]["batch_size"], 16)
        self.assertEqual(models_cfg["lstm_am"]["projection_units"], 64)

        # Models built with explicit YAML config match config=None defaults
        cnn_yaml = build_cnn((24, 8), config=yaml_cfg)
        self.assertEqual(cnn_yaml.get_layer("conv1d").filters, models_cfg["cnn"]["conv_filters"])

        # Caller overrides via both nested and flat dicts
        cnn_ovr = build_cnn(
            (24, 8),
            config={"models": {"cnn": {"conv_filters": 32, "dense_units": 16, "learning_rate": 0.0005}}},
        )
        self.assertEqual(cnn_ovr.get_layer("conv1d").filters, 32)
        self.assertEqual(cnn_ovr.get_layer("dense_hidden").units, 16)
        self.assertAlmostEqual(float(cnn_ovr.optimizer.learning_rate.numpy()), 0.0005, places=7)

        lstm_ovr = build_lstm(
            (24, 8),
            config={"bilstm_1_units": 48, "output_l2_reg": 0.05, "learning_rate": 0.002},
        )
        self.assertEqual(lstm_ovr.get_layer("bilstm_1").forward_layer.units, 48)
        self.assertAlmostEqual(float(lstm_ovr.get_layer("pm25_output").kernel_regularizer.l2), 0.05, places=6)
        self.assertAlmostEqual(float(lstm_ovr.optimizer.learning_rate.numpy()), 0.002, places=7)

        am_ovr = build_lstm_attention(
            (24, 8),
            config={"lstm_am": {"attention_type": "additive", "projection_units": 48, "dropout_rate": 0.2}},
        )
        self.assertIsInstance(am_ovr.get_layer("attention"), tf.keras.layers.AdditiveAttention)
        self.assertEqual(am_ovr.get_layer("project_to_64").units, 48)
        self.assertEqual(tuple(am_ovr.get_layer("project_to_64").output_shape), (None, 24, 48))
        self.assertAlmostEqual(float(am_ovr.get_layer("dropout").rate), 0.2, places=6)

        sample = np.zeros((2, 24, 8), dtype=np.float32)
        for m in (cnn_ovr, lstm_ovr, am_ovr):
            out = m(sample, training=False).numpy()
            self.assertEqual(out.shape, (2, 1))
            self.assertTrue(np.isfinite(out).all())

    def test_invalid_input_shapes_and_model_configs_raise_errors(self) -> None:
        bad_shapes = [
            (24,),
            (4, 24, 8),
            (0, 8),
            (24, 0),
            (-1, 8),
            (True, 8),
        ]
        for builder in (build_cnn, build_lstm, build_lstm_attention):
            for bad_shape in bad_shapes:
                with self.assertRaises(ValueError):
                    builder(bad_shape)  # type: ignore[arg-type]

        # CNN valid-padding sequence length constraints
        with self.assertRaises(ValueError):
            build_cnn((4, 8))  # lookback < kernel_size=5
        with self.assertRaises(ValueError):
            build_cnn((5, 8))  # conv output length 1 < pool_size=2

        # LSTM-AM invalid options
        with self.assertRaises(ValueError):
            build_lstm_attention((24, 8), config={"attention_type": "invalid"})
        with self.assertRaises(ValueError):
            build_lstm_attention((24, 8), config={"projection_units": 0})


class TestTrainingPipelineUtilities(unittest.TestCase):
    """Tests for chronological splitting, train-only scaling, and log/Duan smearing."""

    @staticmethod
    def _make_metadata(
        *,
        n_per_sensor: int = 100,
        sensors: tuple[str, ...] = ("S1", "S2"),
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        base_ts = pd.Timestamp("2023-06-01T00:00:00Z")
        for sid in sensors:
            for i in range(n_per_sensor):
                tgt_ts = base_ts + pd.Timedelta(hours=24 + i)
                rows.append(
                    {
                        "sensor_id": sid,
                        "aqms_id": "A1",
                        "window_start_timestamp": tgt_ts - pd.Timedelta(hours=24),
                        "timestamp": tgt_ts - pd.Timedelta(hours=1),
                        "target_timestamp": tgt_ts,
                        "pm25_observed": True,
                    }
                )
        meta = pd.DataFrame(rows)
        meta["sensor_id"] = meta["sensor_id"].astype("string")
        meta["aqms_id"] = meta["aqms_id"].astype("string")
        meta["pm25_observed"] = meta["pm25_observed"].astype(bool)
        return meta

    def test_chronological_splits_deterministic_per_sensor_and_non_overlapping(self) -> None:
        meta = self._make_metadata(n_per_sensor=100, sensors=("S2", "S1"))
        # Shuffle metadata order and use non-default index to verify index alignment
        shuffled = meta.sample(frac=1.0, random_state=123).copy()
        shuffled.index = shuffled.index + 10

        splits_a = assign_chronological_splits(shuffled)
        splits_b = assign_chronological_splits(shuffled)
        pd.testing.assert_series_equal(splits_a, splits_b)
        self.assertTrue(splits_a.index.equals(shuffled.index))

        for sid in ("S1", "S2"):
            s_mask = shuffled["sensor_id"] == sid
            s_splits = splits_a.loc[s_mask]
            s_ts = shuffled.loc[s_mask, "target_timestamp"]

            self.assertEqual(int((s_splits == "train").sum()), 72)
            self.assertEqual(int((s_splits == "validation").sum()), 8)
            self.assertEqual(int((s_splits == "test").sum()), 20)

            train_ts = s_ts.loc[s_splits == "train"]
            val_ts = s_ts.loc[s_splits == "validation"]
            test_ts = s_ts.loc[s_splits == "test"]
            self.assertLess(train_ts.max(), val_ts.min())
            self.assertLess(val_ts.max(), test_ts.min())

    def test_chronological_splits_small_sensors_and_invalid_inputs(self) -> None:
        # Empty metadata returns empty string Series preserving index
        empty_meta = pd.DataFrame(
            {
                "sensor_id": pd.Series([], dtype="string"),
                "target_timestamp": pd.Series([], dtype="datetime64[ns, UTC]"),
            }
        )
        empty_splits = assign_chronological_splits(empty_meta)
        self.assertTrue(empty_splits.empty)
        self.assertTrue(pd.api.types.is_string_dtype(empty_splits))

        # Small sensor sizes (1, 2, 3, 5) behave deterministically without crashing
        for n, expected in [
            (1, {"train": 1, "validation": 0, "test": 0}),
            (2, {"train": 1, "validation": 0, "test": 1}),
            (3, {"train": 1, "validation": 1, "test": 1}),
            (5, {"train": 3, "validation": 1, "test": 1}),
        ]:
            small_meta = self._make_metadata(n_per_sensor=n, sensors=("S_SMALL",))
            s = assign_chronological_splits(small_meta)
            for label, count in expected.items():
                self.assertEqual(int((s == label).sum()), count)

        valid_meta = self._make_metadata(n_per_sensor=10, sensors=("S1",))
        with self.assertRaises(ValueError):
            assign_chronological_splits(valid_meta, config={"split": {"strategy": "random"}})
        with self.assertRaises(ValueError):
            assign_chronological_splits(
                valid_meta,
                config={"split": {"train_fraction": 0.6, "val_fraction": 0.1, "test_fraction": 0.1}},
            )
        with self.assertRaises(ValueError):
            assign_chronological_splits(valid_meta.drop(columns=["target_timestamp"]))

        dup_meta = pd.concat([valid_meta, valid_meta.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            assign_chronological_splits(dup_meta)

    def test_train_only_feature_scaler_fitting_and_shapes(self) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=10.0, scale=2.0, size=(20, 24, 8)).astype(np.float32)
        # Keep feature 7 constant to verify zero-variance handling
        X_train[:, :, 7] = 660.0

        X_val = rng.normal(loc=500.0, scale=50.0, size=(5, 24, 8)).astype(np.float32)
        X_test = rng.normal(loc=-500.0, scale=100.0, size=(7, 24, 8)).astype(np.float32)

        scaler_state = fit_feature_scaler(X_train)
        self.assertEqual(scaler_state["method"], "standard")
        self.assertEqual(scaler_state["scope"], "global")
        self.assertEqual(scaler_state["n_train_samples"], 20)
        self.assertEqual(scaler_state["scale"][7], 1.0)

        # Verify train mean/std parameters are unaffected by val/test values
        np.testing.assert_allclose(
            scaler_state["mean"],
            X_train.astype(np.float64).mean(axis=(0, 1)),
            rtol=1e-6,
        )

        X_train_s = transform_features(X_train, scaler_state)
        X_val_s = transform_features(X_val, scaler_state)
        X_test_s = transform_features(X_test, scaler_state)

        self.assertEqual(X_train_s.shape, (20, 24, 8))
        self.assertEqual(X_val_s.shape, (5, 24, 8))
        self.assertEqual(X_test_s.shape, (7, 24, 8))
        self.assertEqual(X_train_s.dtype, np.float32)
        self.assertEqual(X_val_s.dtype, np.float32)
        self.assertEqual(X_test_s.dtype, np.float32)

        # Non-constant training features have zero mean and unit std after scaling
        np.testing.assert_allclose(X_train_s[:, :, :7].mean(axis=(0, 1)), 0.0, atol=1e-5)
        np.testing.assert_allclose(X_train_s[:, :, :7].std(axis=(0, 1)), 1.0, atol=1e-5)
        # Constant feature becomes 0.0 everywhere on train
        np.testing.assert_allclose(X_train_s[:, :, 7], 0.0, atol=1e-6)
        # Test was NOT centered on its own distribution
        self.assertLess(float(X_test_s[:, :, 0].mean()), -100.0)

        # Empty val/test arrays preserve shape & float32 dtype; empty/NaN train raises
        empty_x = np.empty((0, 24, 8), dtype=np.float32)
        empty_out = transform_features(empty_x, scaler_state)
        self.assertEqual(empty_out.shape, (0, 24, 8))
        self.assertEqual(empty_out.dtype, np.float32)

        with self.assertRaises(ValueError):
            fit_feature_scaler(empty_x)
        bad_x = X_train.copy()
        bad_x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_feature_scaler(bad_x)

    def test_pm25_target_log1p_inverse_and_invalid_values(self) -> None:
        y_train = np.array([0.0, 4.5, 12.0, 35.0], dtype=np.float32)
        y_test = np.array([1.25, 18.75], dtype=np.float32)

        state = fit_target_transformer(y_train)
        self.assertEqual(state["pm25_target"], "log1p")
        self.assertEqual(state["target_scaling"], "none")
        self.assertTrue(state["apply_duan_smearing"])

        y_train_t = transform_target(y_train, state)
        y_test_t = transform_target(y_test, state)
        self.assertEqual(y_train_t.dtype, np.float32)
        np.testing.assert_allclose(y_train_t, np.log1p(y_train), rtol=1e-6)

        y_test_inv = inverse_transform_target(y_test_t, state)
        self.assertEqual(y_test_inv.dtype, np.float32)
        np.testing.assert_allclose(y_test_inv, y_test, rtol=1e-5, atol=1e-5)

        # Optional train-only target scaling on top of log1p
        scaled_state = fit_target_transformer(y_train, config={"transform": {"target_scaling": "standard"}})
        y_train_std = transform_target(y_train, scaled_state)
        self.assertAlmostEqual(float(y_train_std.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(y_train_std.std()), 1.0, places=5)
        np.testing.assert_allclose(inverse_transform_target(y_train_std, scaled_state), y_train, rtol=1e-5, atol=1e-5)

        # Negative and non-finite targets must be rejected without silent clipping/epsilon
        for bad_y in [
            np.array([-0.01, 5.0], dtype=np.float32),
            np.array([np.nan, 5.0], dtype=np.float32),
            np.array([np.inf, 5.0], dtype=np.float32),
        ]:
            with self.assertRaises(ValueError):
                fit_target_transformer(bad_y)
            with self.assertRaises(ValueError):
                transform_target(bad_y, state)

        # Empty array transform/inverse returns empty float32
        empty_y = np.empty((0,), dtype=np.float32)
        self.assertEqual(transform_target(empty_y, state).shape, (0,))
        self.assertEqual(inverse_transform_target(empty_y, state).shape, (0,))

    def test_duan_smearing_calculation_and_inverse_application(self) -> None:
        # Residuals: [0.0, ln(2.0)] -> exp(residuals) = [1.0, 2.0] -> mean = 1.5
        y_train_log = np.array([1.0, 2.0 + np.log(2.0)], dtype=np.float32)
        y_train_pred_log = np.array([1.0, 2.0], dtype=np.float32)

        smearing = compute_duan_smearing_factor(y_train_log, y_train_pred_log)
        self.assertAlmostEqual(smearing, 1.5, places=6)

        y_train = np.expm1(y_train_log)
        state = fit_target_transformer(y_train)
        state_with_smearing = set_duan_smearing_factor(state, y_train_log, y_train_pred_log)
        self.assertAlmostEqual(state_with_smearing["smearing_factor"], 1.5, places=6)

        pred_log = np.array([np.log(3.0), 0.0], dtype=np.float32)
        inv = inverse_transform_target(pred_log, state_with_smearing)
        # Exact formula: smearing * exp(z) - 1.0 (at z=0, 1.5 * 1 - 1 = 0.5; at z=ln(3), 1.5 * 3 - 1 = 3.5)
        np.testing.assert_allclose(inv, np.array([3.5, 0.5], dtype=np.float32), rtol=1e-5)

        # Invalid inputs rejected
        with self.assertRaises(ValueError):
            compute_duan_smearing_factor(np.array([], dtype=np.float32), np.array([], dtype=np.float32))
        with self.assertRaises(ValueError):
            compute_duan_smearing_factor(np.array([1.0, 2.0]), np.array([1.0]))
        with self.assertRaises(ValueError):
            compute_duan_smearing_factor(np.array([np.nan, 1.0]), np.array([1.0, 1.0]))

    def test_training_config_defaults_and_overrides(self) -> None:
        yaml_cfg = load_yaml(get_project_root() / "configs" / "models.yaml")
        models_cfg = yaml_cfg["models"]

        self.assertIsNone(models_cfg["seed"])
        self.assertIsNone(models_cfg["experiment"]["mask_seed"])
        self.assertIsNone(models_cfg["experiment"]["run_seeds"])
        self.assertEqual(_resolve_seed(None, None), 42)
        self.assertEqual(models_cfg["sequence"]["met_nan_policy"], "drop")
        self.assertEqual(models_cfg["split"]["strategy"], "chronological")
        self.assertAlmostEqual(models_cfg["split"]["train_fraction"], 0.72)
        self.assertAlmostEqual(models_cfg["split"]["val_fraction"], 0.08)
        self.assertAlmostEqual(models_cfg["split"]["test_fraction"], 0.20)
        self.assertEqual(models_cfg["scaling"]["method"], "standard")
        self.assertEqual(models_cfg["scaling"]["scope"], "global")
        self.assertEqual(models_cfg["transform"]["pm25_target"], "log1p")

        # Override split ratios via config
        meta = self._make_metadata(n_per_sensor=10, sensors=("S1",))
        ovr_splits = assign_chronological_splits(
            meta,
            config={"models": {"split": {"train_fraction": 0.6, "val_fraction": 0.2, "test_fraction": 0.2}}},
        )
        self.assertEqual(int((ovr_splits == "train").sum()), 6)
        self.assertEqual(int((ovr_splits == "validation").sum()), 2)
        self.assertEqual(int((ovr_splits == "test").sum()), 2)

        # Override transform pm25_target='none'
        y = np.array([2.0, 4.0], dtype=np.float32)
        no_log_state = fit_target_transformer(y, config={"transform": {"pm25_target": "none"}})
        np.testing.assert_allclose(transform_target(y, no_log_state), y)
        np.testing.assert_allclose(inverse_transform_target(y, no_log_state), y)


class TestStage2TrainingAndPrediction(unittest.TestCase):
    """Tests for model.fit training, checkpointing, predict_model, and prediction formatting."""

    def tearDown(self) -> None:
        tf.keras.backend.clear_session()

    @staticmethod
    def _build_training_bundle(n_hours: int = 60, sensors: tuple[str, ...] = ("S1", "S2")):
        raw_df = _make_panel(n_hours=n_hours, sensors=sensors)
        X, y, meta = build_sequences(raw_df, lookback=24, horizon=1)
        return raw_df, X, y, meta

    def test_train_all_three_models_on_small_dataset_and_original_units(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=60, sensors=("S1", "S2"))
        fast_cfg = {
            "models": {
                "cnn": {"epochs": 2, "batch_size": 8, "early_stopping_patience": 2},
                "lstm": {"epochs": 2, "batch_size": 8, "early_stopping_patience": 2},
                "lstm_am": {"epochs": 2, "batch_size": 8, "early_stopping_patience": 2},
            }
        }

        for model_name in ("cnn", "lstm", "lstm_am"):
            result = train_deep_learning_model(
                model_name,
                X,
                y,
                meta,
                config=fast_cfg,
                raw_df=raw_df,
                run_seed=42,
            )
            self.assertEqual(result["model_name"], model_name)
            self.assertTrue(result["early_stopping_applied"])
            self.assertIn("loss", result["history"])
            self.assertIn("val_loss", result["history"])
            self.assertGreaterEqual(result["epochs_trained"], 1)
            self.assertLessEqual(result["epochs_trained"], 2)
            self.assertIsNotNone(result["target_state"]["smearing_factor"])
            self.assertGreater(result["target_state"]["smearing_factor"], 0.0)

            test_mask = (result["splits"] == "test").to_numpy()
            preds_orig = predict_original_units(
                result["model"],
                X[test_mask],
                result["scaler_state"],
                result["target_state"],
            )
            self.assertEqual(preds_orig.shape, (int(test_mask.sum()),))
            self.assertEqual(preds_orig.dtype, np.float32)
            self.assertTrue(np.isfinite(preds_orig).all())

            pred_df = format_predictions(
                meta.loc[test_mask],
                y[test_mask],
                preds_orig,
                model_name=model_name,
                imputation="none",
                availability=1.0,
                run_seed=42,
                split=result["splits"].loc[test_mask],
                raw_df=raw_df,
            )
            self.assertEqual(tuple(pred_df.columns), PREDICTION_COLUMNS)
            self.assertEqual(len(pred_df), int(test_mask.sum()))
            self.assertTrue((pred_df["scale"] == "original").all())

    def test_validation_early_stopping_and_missing_validation_handling(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=60, sensors=("S1",))
        splits = assign_chronological_splits(meta)

        # Zero out validation labels to test explicit missing-validation policies
        no_val_splits = splits.replace({"validation": "train"})
        self.assertFalse((no_val_splits == "validation").any())

        # Default policy ('error') rejects missing validation without using test data
        with self.assertRaises(ValueError):
            train_deep_learning_model("cnn", X, y, meta, splits=no_val_splits)

        # Explicit opt-in trains without early stopping and still never touches test data
        res_no_es = train_deep_learning_model(
            "cnn",
            X,
            y,
            meta,
            splits=no_val_splits,
            config={
                "models": {
                    "cnn": {"epochs": 2, "batch_size": 8},
                    "training": {"missing_validation_policy": "train_without_early_stopping"},
                }
            },
        )
        self.assertFalse(res_no_es["early_stopping_applied"])
        self.assertFalse(res_no_es["early_stopping_enabled"])
        self.assertFalse(res_no_es["early_stopping_triggered"])
        self.assertIsNone(res_no_es["stopped_epoch"])
        self.assertIsNone(res_no_es["best_epoch"])
        self.assertNotIn("val_loss", res_no_es["history"])
        self.assertEqual(res_no_es["epochs_trained"], 2)

        # With validation present, verify EarlyStopping callback is configured with paper patience=10
        res_es = train_deep_learning_model(
            "cnn",
            X,
            y,
            meta,
            config={"models": {"cnn": {"epochs": 2, "batch_size": 8}}},
        )
        self.assertTrue(res_es["early_stopping_applied"])
        self.assertTrue(res_es["early_stopping_enabled"])
        self.assertEqual(res_es["early_stopping_patience"], 10)
        self.assertIn("val_loss", res_es["history"])
        self.assertFalse(res_es["early_stopping_triggered"])
        self.assertEqual(res_es["stopped_epoch"], 0)
        self.assertEqual(
            res_es["best_epoch"],
            int(np.argmin(res_es["history"]["val_loss"])) + 1,
        )

    @staticmethod
    def _make_deterministic_val_loss_model(val_loss_sequence: list[float]):
        inputs = tf.keras.Input(shape=(24, 8), name="sequence_input")
        flat = tf.keras.layers.Flatten()(inputs)
        outputs = tf.keras.layers.Dense(1, name="pm25_output")(flat)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")

        def _fake_fit(x_tr, y_tr, validation_data=None, epochs=1, callbacks=None, **kwargs):
            cb_list = tf.keras.callbacks.CallbackList(
                callbacks or [], add_history=True, model=model
            )
            cb_list.set_params({"epochs": epochs})
            cb_list.on_train_begin()
            model.stop_training = False
            for epoch_idx in range(epochs):
                if model.stop_training:
                    break
                cb_list.on_epoch_begin(epoch_idx)
                marker = float(epoch_idx + 1)
                weights = [
                    np.zeros_like(w) if w_idx == 0 else np.full_like(w, marker)
                    for w_idx, w in enumerate(model.get_weights())
                ]
                model.set_weights(weights)
                logs: dict[str, float] = {"loss": float(0.5 / (epoch_idx + 1))}
                if validation_data is not None:
                    logs["val_loss"] = float(val_loss_sequence[epoch_idx])
                cb_list.on_epoch_end(epoch_idx, logs=logs)
            cb_list.on_train_end()
            return model.history

        model.fit = _fake_fit  # type: ignore[method-assign]
        return model

    def test_early_stopping_best_weight_restoration_and_manifest_provenance(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=60, sensors=("S1",))
        _make_deterministic_model = self._make_deterministic_val_loss_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Validation present, max_epochs finishes without patience triggering ->
            # best_weights MUST still be restored (matching checkpoint & best_epoch=2) and
            # early_stopping_triggered must be False.
            ckpt_max = tmp / "max_epochs.keras"
            model_max = _make_deterministic_model([0.8, 0.2, 0.5])
            smearing_seen_preds: list[np.ndarray] = []

            def _capture_predict(m, x_arr, batch_size=256):
                val = np.full((len(x_arr),), float(m.get_weights()[-1][0]), dtype=np.float32)
                smearing_seen_preds.append(val)
                return val

            with (
                patch("src.models.training.build_cnn", return_value=model_max),
                patch("src.models.training.predict_model", side_effect=_capture_predict),
            ):
                res_max = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={
                        "models": {
                            "cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                            "transform": {"pm25_target": "log1p", "apply_duan_smearing": True},
                        }
                    },
                    checkpoint_path=ckpt_max,
                )

            self.assertTrue(res_max["early_stopping_applied"])
            self.assertTrue(res_max["early_stopping_enabled"])
            self.assertFalse(res_max["early_stopping_triggered"])
            self.assertEqual(res_max["stopped_epoch"], 0)
            self.assertEqual(res_max["best_epoch"], 2)
            self.assertEqual(res_max["epochs_trained"], 3)
            self.assertAlmostEqual(float(res_max["model"].get_weights()[-1][0]), 2.0, places=6)
            self.assertAlmostEqual(float(smearing_seen_preds[0][0]), 2.0, places=6)

            reloaded_max = tf.keras.models.load_model(str(ckpt_max))
            self.assertAlmostEqual(float(reloaded_max.get_weights()[-1][0]), 2.0, places=6)

            # 2. Patience triggers -> early_stopping_triggered=True, stopped_epoch > 0, best weights retained
            ckpt_trig = tmp / "triggered.keras"
            model_trig = _make_deterministic_model([0.6, 0.15, 0.4, 0.7, 0.9])
            with patch("src.models.training.build_cnn", return_value=model_trig):
                res_trig = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={
                        "models": {
                            "cnn": {"epochs": 5, "batch_size": 8, "early_stopping_patience": 2},
                        }
                    },
                    checkpoint_path=ckpt_trig,
                )
            self.assertTrue(res_trig["early_stopping_applied"])
            self.assertTrue(res_trig["early_stopping_enabled"])
            self.assertTrue(res_trig["early_stopping_triggered"])
            self.assertEqual(res_trig["stopped_epoch"], 3)
            self.assertEqual(res_trig["best_epoch"], 2)
            self.assertEqual(res_trig["epochs_trained"], 4)
            self.assertAlmostEqual(float(res_trig["model"].get_weights()[-1][0]), 2.0, places=6)
            reloaded_trig = tf.keras.models.load_model(str(ckpt_trig))
            self.assertAlmostEqual(float(reloaded_trig.get_weights()[-1][0]), 2.0, places=6)

            # 3. Non-finite val_loss across all epochs -> best_epoch is None and invalid restore is avoided
            model_nan = _make_deterministic_model([float("nan"), float("nan")])
            with patch("src.models.training.build_cnn", return_value=model_nan):
                res_nan = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={
                        "models": {
                            "cnn": {"epochs": 2, "batch_size": 8, "early_stopping_patience": 5},
                        }
                    },
                )
            self.assertTrue(res_nan["early_stopping_enabled"])
            self.assertFalse(res_nan["early_stopping_triggered"])
            self.assertEqual(res_nan["stopped_epoch"], 0)
            self.assertIsNone(res_nan["best_epoch"])
            self.assertAlmostEqual(float(res_nan["model"].get_weights()[-1][0]), 2.0, places=6)

            # 4. Propagation into history.json and run_manifest.json via runner
            panel_csv = tmp / "es_panel.csv"
            panel_df = _make_panel(n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6"))
            panel_df.to_csv(panel_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            es_out = tmp / "es_runner_out"
            model_runner = _make_deterministic_model([0.9, 0.3, 0.7])
            with patch("src.models.training.build_cnn", return_value=model_runner):
                idx = run_dl_experiment_matrix(
                    dataset_path=panel_csv,
                    output_dir=es_out,
                    config={
                        "models": {
                            "cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                        }
                    },
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    run_seeds=[42],
                    save_checkpoints=True,
                    fail_fast=True,
                )
            cell_dir = es_out / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            saved_hist = json.loads((cell_dir / "history.json").read_text(encoding="utf-8"))
            saved_man = json.loads((cell_dir / "run_manifest.json").read_text(encoding="utf-8"))
            reloaded_ckpt = tf.keras.models.load_model(cell_dir / "checkpoint.keras")
            self.assertAlmostEqual(float(reloaded_ckpt.get_weights()[-1][0]), 2.0, places=6)
            for payload in (saved_hist, saved_man, idx["cells"][0]):
                self.assertTrue(payload["early_stopping_applied"])
                self.assertTrue(payload["early_stopping_enabled"])
                self.assertFalse(payload["early_stopping_triggered"])
                self.assertEqual(payload["stopped_epoch"], 0)
                self.assertEqual(payload["best_epoch"], 2)
                self.assertEqual(payload["epochs_trained"], 3)

    def test_early_stopping_non_finite_sequences_and_checkpoint_resume_policy(self) -> None:
        _, X, y, meta = self._build_training_bundle(n_hours=60, sensors=("S1",))
        nan = float("nan")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # A. Leading/intervening NaNs with finite improvements preserve best_epoch, model, & checkpoint
            finite_after_nan_cases = [
                ("nan_then_down", [nan, 0.4, 0.3], 5, 3, 3.0),
                ("nan_best_middle", [nan, 0.3, 0.4], 5, 2, 2.0),
                ("middle_nan", [0.4, nan, 0.3], 5, 3, 3.0),
            ]
            for name, seq, patience, exp_best_epoch, exp_weight in finite_after_nan_cases:
                ckpt_path = tmp / f"{name}.keras"
                det_model = self._make_deterministic_val_loss_model(seq)
                with patch("src.models.training.build_cnn", return_value=det_model):
                    res = train_deep_learning_model(
                        "cnn",
                        X,
                        y,
                        meta,
                        config={"models": {"cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": patience}}},
                        checkpoint_path=ckpt_path,
                    )
                self.assertTrue(res["early_stopping_applied"])
                self.assertTrue(res["early_stopping_enabled"])
                self.assertFalse(res["early_stopping_triggered"])
                self.assertEqual(res["stopped_epoch"], 0)
                self.assertEqual(res["best_epoch"], exp_best_epoch)
                self.assertEqual(res["checkpoint_path"], str(ckpt_path))
                self.assertTrue(ckpt_path.exists())
                self.assertAlmostEqual(float(res["model"].get_weights()[-1][0]), exp_weight, places=6)
                reloaded = tf.keras.models.load_model(str(ckpt_path))
                self.assertAlmostEqual(float(reloaded.get_weights()[-1][0]), exp_weight, places=6)

            # B. [NaN, NaN, NaN] with patience=5 -> no best_epoch, keeps final epoch 3 weights, checkpoint_path=None
            ckpt_nan5 = tmp / "all_nan_p5.keras"
            model_nan5 = self._make_deterministic_val_loss_model([nan, nan, nan])
            with patch("src.models.training.build_cnn", return_value=model_nan5):
                res_nan5 = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={"models": {"cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5}}},
                    checkpoint_path=ckpt_nan5,
                )
            self.assertTrue(res_nan5["early_stopping_applied"])
            self.assertTrue(res_nan5["early_stopping_enabled"])
            self.assertFalse(res_nan5["early_stopping_triggered"])
            self.assertEqual(res_nan5["stopped_epoch"], 0)
            self.assertIsNone(res_nan5["best_epoch"])
            self.assertIsNone(res_nan5["checkpoint_path"])
            self.assertFalse(ckpt_nan5.exists())
            self.assertAlmostEqual(float(res_nan5["model"].get_weights()[-1][0]), 3.0, places=6)

            # C. [NaN, NaN, NaN] with patience=2 -> patience triggers, must NOT restore epoch 1 weights (stays at epoch 2)
            ckpt_nan2 = tmp / "all_nan_p2.keras"
            model_nan2 = self._make_deterministic_val_loss_model([nan, nan, nan])
            with patch("src.models.training.build_cnn", return_value=model_nan2):
                res_nan2 = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={"models": {"cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 2}}},
                    checkpoint_path=ckpt_nan2,
                )
            self.assertTrue(res_nan2["early_stopping_applied"])
            self.assertTrue(res_nan2["early_stopping_enabled"])
            self.assertTrue(res_nan2["early_stopping_triggered"])
            self.assertEqual(res_nan2["stopped_epoch"], 1)
            self.assertEqual(res_nan2["epochs_trained"], 2)
            self.assertIsNone(res_nan2["best_epoch"])
            self.assertIsNone(res_nan2["checkpoint_path"])
            self.assertFalse(ckpt_nan2.exists())
            self.assertAlmostEqual(float(res_nan2["model"].get_weights()[-1][0]), 2.0, places=6)

            # D. Infinite val_loss values are likewise never cached or restored
            ckpt_inf = tmp / "all_inf_p2.keras"
            model_inf = self._make_deterministic_val_loss_model([float("inf"), float("-inf"), float("inf")])
            with patch("src.models.training.build_cnn", return_value=model_inf):
                res_inf = train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config={"models": {"cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 2}}},
                    checkpoint_path=ckpt_inf,
                )
            self.assertTrue(res_inf["early_stopping_triggered"])
            self.assertEqual(res_inf["stopped_epoch"], 1)
            self.assertIsNone(res_inf["best_epoch"])
            self.assertIsNone(res_inf["checkpoint_path"])
            self.assertFalse(ckpt_inf.exists())
            self.assertAlmostEqual(float(res_inf["model"].get_weights()[-1][0]), 2.0, places=6)

            # E. Runner provenance + resume policy for all-NaN run vs missing finite checkpoint
            panel_csv = tmp / "nan_panel.csv"
            panel_df = _make_panel(n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6"))
            panel_df.to_csv(panel_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            out_dir = tmp / "nan_runner_out"

            cnn_nan_model = self._make_deterministic_val_loss_model([nan, nan, nan])
            with patch("src.models.training.build_cnn", return_value=cnn_nan_model):
                idx_first = run_dl_experiment_matrix(
                    dataset_path=panel_csv,
                    output_dir=out_dir,
                    config={"models": {"cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5}}},
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    run_seeds=[42],
                    save_checkpoints=True,
                    fail_fast=True,
                )

            cnn_dir = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            cnn_man = json.loads((cnn_dir / "run_manifest.json").read_text(encoding="utf-8"))
            cnn_hist = json.loads((cnn_dir / "history.json").read_text(encoding="utf-8"))
            self.assertFalse((cnn_dir / "checkpoint.keras").exists())
            self.assertIsNone(cnn_man["best_epoch"])
            self.assertIsNone(cnn_man["artifacts"]["checkpoint_keras"])
            self.assertIsNone(cnn_hist["best_epoch"])
            self.assertNotIn("checkpoint_keras", cnn_hist)
            self.assertIsNone(idx_first["cells"][0]["artifacts"]["checkpoint_keras"])

            # Incrementally resume CNN while running LSTM (with finite losses and real checkpoint)
            lstm_fin_model = self._make_deterministic_val_loss_model([0.9, 0.3, 0.7])
            with (
                patch("src.models.training.build_cnn", side_effect=AssertionError("CNN should resume cleanly without retraining")),
                patch("src.models.training.build_lstm", return_value=lstm_fin_model),
            ):
                idx_resumed = run_dl_experiment_matrix(
                    dataset_path=panel_csv,
                    output_dir=out_dir,
                    config={
                        "models": {
                            "cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                            "lstm": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                        }
                    },
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    run_seeds=[42],
                    save_checkpoints=True,
                    resume=True,
                    fail_fast=True,
                )
            by_model = {c["model"]: c for c in idx_resumed["cells"]}
            self.assertEqual(by_model["cnn"]["runner_action"], "resumed_skipped")
            self.assertIsNone(by_model["cnn"]["artifacts"]["checkpoint_keras"])
            self.assertEqual(by_model["lstm"]["runner_action"], "executed")
            self.assertIsNotNone(by_model["lstm"]["artifacts"]["checkpoint_keras"])
            self.assertTrue(idx_resumed["condition_consistency"][0]["keys_verified_identical"])

            # Deleting LSTM's checkpoint or tampering checkpoint_keras=None must fail resume clearly
            lstm_dir = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_lstm" / "seed_42"
            (lstm_dir / "checkpoint.keras").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or empty checkpoint.keras"):
                run_dl_experiment_matrix(
                    dataset_path=panel_csv,
                    output_dir=out_dir,
                    config={
                        "models": {
                            "cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                            "lstm": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                        }
                    },
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    run_seeds=[42],
                    save_checkpoints=True,
                    resume=True,
                    fail_fast=True,
                )
            tampered_man = json.loads((lstm_dir / "run_manifest.json").read_text(encoding="utf-8"))
            tampered_man["artifacts"]["checkpoint_keras"] = None
            (lstm_dir / "run_manifest.json").write_text(json.dumps(tampered_man, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing or empty checkpoint.keras"):
                run_dl_experiment_matrix(
                    dataset_path=panel_csv,
                    output_dir=out_dir,
                    config={
                        "models": {
                            "cnn": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                            "lstm": {"epochs": 3, "batch_size": 8, "early_stopping_patience": 5},
                        }
                    },
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    run_seeds=[42],
                    save_checkpoints=True,
                    resume=True,
                    fail_fast=True,
                )

    def test_checkpoint_creation_reload_and_no_silent_overwrite(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=55, sensors=("S1",))
        cfg = {"models": {"cnn": {"epochs": 2, "batch_size": 8}}}

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_dir = Path(tmpdir) / "nested" / "ckpts"
            res = train_deep_learning_model(
                "cnn",
                X,
                y,
                meta,
                config=cfg,
                checkpoint_dir=nested_dir,
                run_seed=42,
            )
            ckpt = Path(res["checkpoint_path"])
            self.assertTrue(ckpt.exists())
            self.assertEqual(ckpt.parent, nested_dir)

            reloaded = tf.keras.models.load_model(ckpt)
            X_scaled = transform_features(X[:4], res["scaler_state"])
            np.testing.assert_allclose(
                predict_model(res["model"], X_scaled),
                predict_model(reloaded, X_scaled),
                atol=1e-6,
            )

            # Attempting to write to the same checkpoint without overwrite raises FileExistsError
            with self.assertRaises(FileExistsError):
                train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config=cfg,
                    checkpoint_dir=nested_dir,
                    run_seed=42,
                )

            # Explicit overwrite=True succeeds
            res_ovr = train_deep_learning_model(
                "cnn",
                X,
                y,
                meta,
                config=cfg,
                checkpoint_path=ckpt,
                overwrite_checkpoint=True,
                run_seed=42,
            )
            self.assertEqual(Path(res_ovr["checkpoint_path"]), ckpt)

            # Supplying both checkpoint_path and checkpoint_dir is rejected
            with self.assertRaises(ValueError):
                train_deep_learning_model(
                    "cnn",
                    X,
                    y,
                    meta,
                    config=cfg,
                    checkpoint_path=ckpt,
                    checkpoint_dir=nested_dir,
                )

    def test_predict_model_empty_and_invalid_inputs(self) -> None:
        model = build_cnn((24, 8))
        valid_x = np.random.default_rng(1).normal(size=(4, 24, 8)).astype(np.float32)
        preds = predict_model(model, valid_x)
        self.assertEqual(preds.shape, (4,))
        self.assertEqual(preds.dtype, np.float32)
        self.assertTrue(np.isfinite(preds).all())

        # Empty valid-shape input returns empty float32 array
        empty_x = np.empty((0, 24, 8), dtype=np.float32)
        empty_preds = predict_model(model, empty_x)
        self.assertEqual(empty_preds.shape, (0,))
        self.assertEqual(empty_preds.dtype, np.float32)

        # Invalid shapes and NaNs rejected
        with self.assertRaises(ValueError):
            predict_model(model, np.zeros((4, 24), dtype=np.float32))
        with self.assertRaises(ValueError):
            predict_model(model, np.empty((0, 24, 7), dtype=np.float32))

        nan_x = valid_x.copy()
        nan_x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict_model(model, nan_x)

        class _BadNaNModel:
            input_shape = (None, 24, 8)

            def predict(self, x, batch_size=256, verbose=0):
                return np.full((len(x), 1), np.nan, dtype=np.float32)

        with self.assertRaises(ValueError):
            predict_model(_BadNaNModel(), valid_x)

    def test_format_predictions_alignment_ground_truth_guard_and_validation(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=40, sensors=("S1", "S2"))
        # Shuffle metadata order to verify row order is preserved
        perm = meta.sample(frac=1.0, random_state=9)
        y_perm = y[perm.index.to_numpy()]
        y_pred_a = y_perm + 0.5
        y_pred_b = y_perm - 0.25

        df_a = format_predictions(
            perm,
            y_perm,
            y_pred_a,
            model_name="cnn",
            imputation="none",
            availability=0.9,
            run_seed=42,
            split="test",
            raw_df=raw_df,
        )
        self.assertEqual(tuple(df_a.columns), PREDICTION_COLUMNS)
        self.assertEqual(df_a["sensor_id"].tolist(), perm["sensor_id"].tolist())
        self.assertEqual(df_a["target_timestamp"].tolist(), perm["target_timestamp"].tolist())

        # Align another model sorted differently using (sensor_id, target_timestamp) key
        df_b = format_predictions(
            meta,
            y,
            y_perm[np.argsort(perm.index.to_numpy())] - 0.25,
            model_name="lstm",
            imputation="none",
            availability=0.9,
            run_seed=42,
            split="test",
            raw_df=raw_df,
        )
        aligned = align_predictions_by_key(df_a, df_b)
        self.assertEqual(len(aligned), len(df_a))
        np.testing.assert_allclose(
            aligned["y_true_ref"].to_numpy(),
            aligned["y_true_cand"].to_numpy(),
            atol=1e-5,
        )

        # Length mismatch, non-original scale, duplicate keys, unobserved targets rejected
        with self.assertRaises(ValueError):
            format_predictions(
                meta, y[:-1], y, model_name="cnn", imputation="none",
                availability=0.9, run_seed=42, split="test",
            )
        with self.assertRaises(ValueError):
            format_predictions(
                meta, y, y, model_name="cnn", imputation="none",
                availability=0.9, run_seed=42, split="test", scale="log1p",
            )
        dup_meta = pd.concat([meta, meta.iloc[[0]]], ignore_index=True)
        dup_y = np.concatenate([y, y[:1]])
        with self.assertRaises(ValueError):
            format_predictions(
                dup_meta, dup_y, dup_y, model_name="cnn", imputation="none",
                availability=0.9, run_seed=42, split="test",
            )

        bad_obs_meta = meta.copy()
        bad_obs_meta.loc[bad_obs_meta.index[0], "pm25_observed"] = False
        with self.assertRaises(ValueError):
            format_predictions(
                bad_obs_meta, y, y, model_name="cnn", imputation="none",
                availability=0.9, run_seed=42, split="test",
            )

        # Mismatch against raw_df (e.g. imputed value supplied as y_true) must fail
        tampered_y = y.copy()
        tampered_y[0] += 5.0
        with self.assertRaises(ValueError):
            format_predictions(
                meta, tampered_y, y, model_name="cnn", imputation="kriging",
                availability=0.9, run_seed=42, split="test", raw_df=raw_df,
            )

        # Artificially masked target flagged by mask must fail
        bad_mask = raw_df[["sensor_id", "timestamp"]].copy()
        bad_mask["artificially_masked"] = False
        bad_mask.loc[
            (bad_mask["sensor_id"] == meta["sensor_id"].iloc[0])
            & (bad_mask["timestamp"] == meta["target_timestamp"].iloc[0]),
            "artificially_masked",
        ] = True
        with self.assertRaises(ValueError):
            format_predictions(
                meta, y, y, model_name="cnn", imputation="mean",
                availability=0.9, run_seed=42, split="test", mask=bad_mask,
            )

    def test_no_test_data_enters_model_fit_or_transforms(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=55, sensors=("S1",))
        splits = assign_chronological_splits(meta)
        test_mask = (splits == "test").to_numpy()
        self.assertTrue(test_mask.any())

        X_mut = X.copy()
        y_mut = y.copy()
        X_mut[test_mask] = 9999.0
        y_mut[test_mask] = 5000.0

        cfg = {"models": {"cnn": {"epochs": 2, "batch_size": 8}}}
        res_clean = train_deep_learning_model("cnn", X, y, meta, config=cfg, run_seed=42)
        weights_clean = [w.copy() for w in res_clean["model"].get_weights()]
        tf.keras.backend.clear_session()

        res_mut = train_deep_learning_model("cnn", X_mut, y_mut, meta, config=cfg, run_seed=42)
        weights_mut = res_mut["model"].get_weights()

        self.assertEqual(res_clean["scaler_state"], res_mut["scaler_state"])
        self.assertEqual(res_clean["target_state"], res_mut["target_state"])
        self.assertEqual(res_clean["history"], res_mut["history"])
        for w_a, w_b in zip(weights_clean, weights_mut):
            np.testing.assert_allclose(w_a, w_b, atol=1e-7)

    def test_invalid_model_name_and_invalid_training_inputs(self) -> None:
        raw_df, X, y, meta = self._build_training_bundle(n_hours=40, sensors=("S1",))
        with self.assertRaises(ValueError):
            train_deep_learning_model("random_forest", X, y, meta)
        with self.assertRaises(ValueError):
            train_deep_learning_model("cnn", X[:-1], y, meta)
        with self.assertRaises(ValueError):
            train_deep_learning_model("cnn", X, y[:-1], meta)

        # Validation-only or test-only splits with empty train must fail
        splits_no_train = assign_chronological_splits(meta).replace({"train": "validation"})
        with self.assertRaises(ValueError):
            train_deep_learning_model("cnn", X, y, meta, splits=splits_no_train)


class TestExperimentRunnerAndCLI(unittest.TestCase):
    """Tests for Stage 3 runner orchestration, leakage audit, resumability, and CLI."""

    def tearDown(self) -> None:
        tf.keras.backend.clear_session()

    @staticmethod
    def _save_temp_panel_csv(tmpdir: str, *, n_hours: int = 60, sensors: tuple[str, ...] = ("S1", "S2")) -> tuple[Path, pd.DataFrame]:
        df = _make_panel(n_hours=n_hours, sensors=sensors)
        csv_path = Path(tmpdir) / "panel.csv"
        df.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
        return csv_path, df

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, *, splits=None, checkpoint_path=None, run_seed=None, **kwargs):
        if checkpoint_path is not None:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            Path(checkpoint_path).write_bytes(b"mock-keras-ckpt")
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.25], "val_loss": [0.30]},
            "scaler_state": {"method": "standard", "scope": "global", "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "target_scaling": "none", "apply_duan_smearing": True, "smearing_factor": 1.05},
            "splits": splits,
            "run_seed": int(run_seed or 42),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
            "early_stopping_applied": True,
            "epochs_trained": 1,
            "batch_size": 16,
            "max_epochs": 1,
            "early_stopping_patience": 10,
        }

    def test_imputation_leakage_audit_detects_unresolved_risks(self) -> None:
        cfg = load_experiment_config()

        none_audit = audit_imputation_leakage("none", cfg)
        self.assertTrue(none_audit["strict_leakage_free"])
        self.assertEqual(none_audit["unresolved_risks"], [])

        knn_audit = audit_imputation_leakage("knn", cfg)
        self.assertTrue(knn_audit["strict_leakage_free"])

        mean_ts_audit = audit_imputation_leakage("mean", cfg)
        self.assertTrue(mean_ts_audit["strict_leakage_free"])

        cfg_hod = load_experiment_config(
            overrides={"missingness": {"imputation": {"mean": {"grouping_key": "hour_of_day"}}}}
        )
        mean_hod_audit = audit_imputation_leakage("mean", cfg_hod)
        self.assertFalse(mean_hod_audit["strict_leakage_free"])
        self.assertTrue(len(mean_hod_audit["unresolved_risks"]) > 0)

        krig_default_audit = audit_imputation_leakage("kriging", cfg)
        self.assertFalse(krig_default_audit["strict_leakage_free"])
        self.assertIn("pooled_empirical_ols", krig_default_audit["unresolved_risks"][0])

        cfg_pt = load_experiment_config(
            overrides={"missingness": {"imputation": {"kriging": {"variogram_fitting": "per_timestamp_ols"}}}}
        )
        krig_pt_audit = audit_imputation_leakage("kriging", cfg_pt)
        self.assertTrue(krig_pt_audit["strict_leakage_free"])
        self.assertEqual(krig_pt_audit["met_nan_policy"], "drop")

        cfg_bad_th = load_experiment_config(
            overrides={"missingness": {"imputation": {"kriging": {"variogram_fitting": "per_timestamp_ols", "temporal_handling": "spatiotemporal_window"}}}}
        )
        krig_th_audit = audit_imputation_leakage("kriging", cfg_bad_th)
        self.assertFalse(krig_th_audit["strict_leakage_free"])
        self.assertTrue(any("temporal_handling" in r for r in krig_th_audit["unresolved_risks"]))

    def test_shared_keys_custom_splits_and_ground_truth_across_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, raw_df = self._save_temp_panel_csv(
                tmpdir, n_hours=80, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "exp_out"

            custom_cfg = {
                "models": {
                    "split": {
                        "strategy": "chronological",
                        "train_fraction": 0.60,
                        "val_fraction": 0.15,
                        "test_fraction": 0.25,
                    }
                }
            }

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.full(len(X_sub), 12.34, dtype=np.float32)),
            ):
                index = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    config=custom_cfg,
                    availabilities=[0.9],
                    imputations=["mean", "kriging"],
                    models=["cnn", "lstm", "lstm_am"],
                    mask_seed=42,
                    run_seeds=[7],
                    save_checkpoints=True,
                )

            self.assertEqual(mock_train.call_count, 6)
            self.assertEqual(index["total_cells"], 6)
            self.assertEqual(index["status_counts"], {"completed": 6})
            self.assertFalse(index["is_synthetic"])
            # Kriging default pooled_empirical_ols prevents strict_leakage_free=True
            self.assertFalse(index["strict_leakage_free"])
            self.assertTrue(any("pooled_empirical_ols" in r for r in index["unresolved_leakage_risks"]))

            # Verify custom split counts (not hardcoded 72/8/20) and identical keys across 3 models
            for cond in index["condition_consistency"]:
                self.assertTrue(cond["keys_verified_identical"])
                counts = cond["split_counts"]
                total = counts["train"] + counts["validation"] + counts["test"]
                self.assertGreater(total, 0)
                self.assertAlmostEqual(counts["test"] / total, 0.25, delta=0.05)

            for imp_method in ("mean", "kriging"):
                key_sets = []
                for m_name in ("cnn", "lstm", "lstm_am"):
                    p_csv = out_dir / "avail_0.9" / "mask_42" / f"imp_{imp_method}" / f"model_{m_name}" / "seed_7" / "predictions.csv"
                    manifest_json = p_csv.parent / "run_manifest.json"
                    self.assertTrue(p_csv.exists())
                    self.assertTrue(manifest_json.exists())

                    pred_df = pd.read_csv(p_csv, dtype={"sensor_id": "string"})
                    pred_df["target_timestamp"] = pd.to_datetime(pred_df["target_timestamp"], utc=True)
                    key_sets.append(pred_df[["sensor_id", "target_timestamp"]])

                    # Ground truth y_true matches genuine raw_df pm25 exactly
                    joined = pred_df.merge(
                        raw_df[["sensor_id", "timestamp", "pm25", "pm25_observed"]],
                        left_on=["sensor_id", "target_timestamp"],
                        right_on=["sensor_id", "timestamp"],
                        how="left",
                    )
                    self.assertTrue(bool(joined["pm25_observed"].all()))
                    np.testing.assert_allclose(joined["y_true"], joined["pm25"], atol=1e-5)

                pd.testing.assert_frame_equal(key_sets[0], key_sets[1])
                pd.testing.assert_frame_equal(key_sets[0], key_sets[2])

    def test_no_sequences_handling_for_sparse_none_condition(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 24 hours with 1h horizon yields 0 windows
            csv_path, _ = self._save_temp_panel_csv(tmpdir, n_hours=24, sensors=("S1",))
            out_dir = Path(tmpdir) / "empty_seq_out"

            index = run_dl_experiment_matrix(
                dataset_path=csv_path,
                output_dir=out_dir,
                availabilities=[0.9],
                imputations=["none"],
                models=["cnn"],
                run_seeds=[42],
                save_checkpoints=False,
            )
            self.assertEqual(index["status_counts"], {"skipped_no_sequences": 1})
            cell_dir = out_dir / "avail_0.9" / "mask_42" / "imp_none" / "model_cnn" / "seed_42"
            manifest = json.loads((cell_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "skipped_no_sequences")
            self.assertEqual(manifest["sequence_count"], 0)
            self.assertFalse((cell_dir / "predictions.csv").exists())

    def test_resume_existing_protection_and_failure_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "resume_out"

            # 1. Run CNN first
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                self.assertEqual(mock_train.call_count, 1)

            # 2. Re-running without resume/overwrite must fail rather than overwrite
            with self.assertRaises(FileExistsError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    run_seeds=[42],
                    save_checkpoints=False,
                )

            # 3. Resume=True skips CNN and runs only LSTM
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                resumed = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 1)
                self.assertEqual(resumed["cells"][0]["runner_action"], "resumed_skipped")
                self.assertEqual(resumed["cells"][1]["runner_action"], "executed")

            # 4. Failed cell writes status='failed' manifest and continues matrix when fail_fast=False
            def _fail_on_lstm_am(model_name, *args, **kwargs):
                if model_name == "lstm_am":
                    raise RuntimeError("Simulated OOM failure")
                return self._mock_train_result(model_name, *args, **kwargs)

            fail_dir = Path(tmpdir) / "fail_out"
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=_fail_on_lstm_am),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                fail_index = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=fail_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm_am", "cnn"],
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                )

            self.assertEqual(fail_index["status_counts"], {"failed": 1, "completed": 1})
            self.assertFalse(fail_index["condition_consistency"][0]["keys_verified_identical"])
            self.assertEqual(fail_index["condition_consistency"][0]["key_verification_status"], "failed_or_incomplete")
            failed_manifest = json.loads(
                (fail_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_lstm_am" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(failed_manifest["status"], "failed")
            self.assertEqual(failed_manifest["error_type"], "RuntimeError")
            self.assertIn("Simulated OOM failure", failed_manifest["error_message"])
            self.assertFalse(
                (fail_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_lstm_am" / "seed_42" / "predictions.csv").exists()
            )

    def test_synthetic_smoke_run_and_cli_safe_defaults(self) -> None:
        # Calling CLI without --dataset or --smoke exits cleanly with argument error (never runs 36 cells)
        with self.assertRaises(SystemExit) as ctx:
            cli_main([])
        self.assertNotEqual(ctx.exception.code, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            smoke_dir = Path(tmpdir) / "smoke_cli"
            rc = cli_main(["--smoke", "--output-dir", str(smoke_dir)])
            self.assertEqual(rc, 0)

            index = json.loads((smoke_dir / "experiment_index.json").read_text(encoding="utf-8"))
            self.assertTrue(index["is_synthetic"])
            self.assertIn("SYNTHETIC", index["purpose"])
            self.assertEqual(index["total_cells"], 1)
            self.assertEqual(index["status_counts"], {"completed": 1})

            cell_dir = smoke_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            manifest = json.loads((cell_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["is_synthetic"])
            self.assertEqual(manifest["status"], "completed")
            self.assertTrue(manifest["imputation_leakage_audit"]["strict_leakage_free"])
            # Full resolved hyperparameters recorded even when --smoke passed only epochs=1
            hp = manifest["configuration"]["model_hyperparams"]
            self.assertEqual(hp["epochs"], 1)
            self.assertEqual(hp["conv_filters"], 64)
            self.assertAlmostEqual(float(hp["learning_rate"]), 0.0001, places=7)
            self.assertTrue(len(manifest["reproduction_assumptions"]) > 0)

            preds = pd.read_csv(cell_dir / "predictions.csv")
            self.assertEqual(tuple(preds.columns), PREDICTION_COLUMNS)
            self.assertGreater(len(preds), 0)
            self.assertTrue((preds["scale"] == "original").all())

            # Also verify single-cell API directly
            cell_res = run_dl_experiment_cell(
                dataset_path=load_experiment_config()["data"]["synthetic"]["output_path"],
                availability=0.9,
                imputation="mean",
                model_name="cnn",
                output_dir=Path(tmpdir) / "cell_api",
                config={"models": {"cnn": {"epochs": 1, "batch_size": 32}}},
                save_checkpoints=False,
            )
            self.assertEqual(cell_res["status"], "completed")
            self.assertTrue(cell_res["is_synthetic"])

    def test_global_chronological_split_prevents_cross_sensor_leakage(self) -> None:
        # S1 has 100 full hours; S2 has a 25-hour outage in hours 35..59 (75 hours total)
        raw_df = _make_panel(n_hours=100, sensors=("S1", "S2"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")
        s2_outage = (raw_df["sensor_id"] == "S2") & (
            (raw_df["timestamp"] >= t0 + pd.Timedelta(hours=35))
            & (raw_df["timestamp"] < t0 + pd.Timedelta(hours=60))
        )
        unequal_df = raw_df.loc[~s2_outage].copy()

        X, y, meta = build_sequences(unequal_df, lookback=24, horizon=1)
        self.assertGreater(len(X), 0)

        # Default global_timestamp keeps train/val/test calendar boundaries strictly separated across sensors
        global_splits = assign_chronological_splits(meta)
        global_audit = audit_split_temporal_separation(meta, global_splits)
        self.assertFalse(global_audit["has_temporal_overlap"])

        s1_train_max = meta.loc[(meta["sensor_id"] == "S1") & (global_splits == "train"), "target_timestamp"].max()
        s2_train_max = meta.loc[(meta["sensor_id"] == "S2") & (global_splits == "train"), "target_timestamp"].max()
        s1_test_min = meta.loc[(meta["sensor_id"] == "S1") & (global_splits == "test"), "target_timestamp"].min()
        s2_test_min = meta.loc[(meta["sensor_id"] == "S2") & (global_splits == "test"), "target_timestamp"].min()
        self.assertLess(s1_train_max, s2_test_min)
        self.assertLess(s2_train_max, s1_test_min)

        # Legacy per_sensor_count produces asynchronous overlapping dates on unequal sensors
        legacy_splits = assign_chronological_splits(
            meta, config={"split": {"boundary_mode": "per_sensor_count"}}
        )
        legacy_audit = audit_split_temporal_separation(meta, legacy_splits)
        self.assertTrue(legacy_audit["has_temporal_overlap"])

        # Runner flags per_sensor_count overlap with strict_leakage_free=False
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "unequal.csv"
            unequal_df.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                res_legacy = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=Path(tmpdir) / "legacy_out",
                    config={"models": {"split": {"boundary_mode": "per_sensor_count"}}},
                    availabilities=[0.9],
                    imputations=["knn"],
                    models=["cnn"],
                    save_checkpoints=False,
                )
            self.assertFalse(res_legacy["strict_leakage_free"])
            self.assertTrue(any("TEMPORAL_SPLIT_OVERLAP" in r for r in res_legacy["unresolved_leakage_risks"]))

    def test_resume_mask_seed_isolation_config_mismatch_and_index_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "resume_merge_out"

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                # Run CNN with mask_seed=42
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                # Run CNN with mask_seed=99 in the same output_dir + resume=True -> runs separately in mask_99
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=99,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 2)
                self.assertTrue((out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "predictions.csv").exists())
                self.assertTrue((out_dir / "avail_0.9" / "mask_99" / "imp_mean" / "model_cnn" / "seed_42" / "predictions.csv").exists())

                # Resume CNN + newly execute LSTM under mask_seed=42 -> merges experiment_index.json
                merged_idx = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 3)
                self.assertTrue(merged_idx["condition_consistency"][0]["keys_verified_identical"])
                disk_idx = json.loads((out_dir / "experiment_index.json").read_text(encoding="utf-8"))
                self.assertEqual(disk_idx["total_cells"], 3)
                self.assertEqual(sorted(disk_idx["models"]), ["cnn", "lstm"])

            # Changed config (epochs=5) with resume=True must fail loudly rather than reusing stale outputs
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    config={"models": {"cnn": {"epochs": 5}}},
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )

    def test_disjoint_incremental_resume_cross_checks_siblings_and_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "disjoint_resume_out"

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                # 1. Run CNN alone
                idx1 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                self.assertEqual(mock_train.call_count, 1)
                self.assertEqual(idx1["total_cells"], 1)

                # 2. Run LSTM alone with resume=True (CNN omitted from models)
                idx2 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 2)
                cond = idx2["condition_consistency"][0]
                self.assertTrue(cond["keys_verified_identical"])
                self.assertEqual(cond["key_verification_status"], "verified")
                self.assertEqual(cond["verified_model_seed_count"], 2)
                self.assertEqual(cond["expected_model_seed_count"], 2)

                disk_idx = json.loads((out_dir / "experiment_index.json").read_text(encoding="utf-8"))
                self.assertEqual(disk_idx["total_cells"], 2)
                self.assertEqual(sorted(disk_idx["models"]), ["cnn", "lstm"])
                self.assertEqual(disk_idx["condition_consistency"][0]["verified_model_seed_count"], 2)
                self.assertEqual(disk_idx["condition_consistency"][0]["expected_model_seed_count"], 2)

            # 3. Tamper saved CNN prediction keys (keeping valid ISO timestamps & row count)
            cnn_preds_path = (
                out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "predictions.csv"
            )
            cnn_preds_df = pd.read_csv(cnn_preds_path, dtype={"sensor_id": "string"})
            self.assertGreaterEqual(len(cnn_preds_df), 2)
            # Swap two target_timestamp entries so order/keys diverge without breaking schema
            ts_values = cnn_preds_df["target_timestamp"].tolist()
            swap_idx = next(i for i in range(1, len(ts_values)) if ts_values[i] != ts_values[0])
            ts_values[0], ts_values[swap_idx] = ts_values[swap_idx], ts_values[0]
            cnn_preds_df["target_timestamp"] = ts_values
            cnn_preds_df.to_csv(cnn_preds_path, index=False)

            # All-model resume pass must reject tampered keys
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )

            # Disjoint resume pass for lstm_am must also detect tampered sibling CNN keys before training
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train_tamper,
                self.assertRaises(ValueError),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm_am"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
            self.assertEqual(mock_train_tamper.call_count, 0)

    def test_failed_sibling_keeps_condition_unverified_on_disjoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "failed_sibling_resume_out"

            # 1. Fail CNN cleanly (fail_fast=False -> status='failed' manifest written)
            with patch("src.models.runner.train_deep_learning_model", side_effect=RuntimeError("Simulated CNN crash")):
                idx1 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                )
            self.assertEqual(idx1["status_counts"], {"failed": 1})
            self.assertFalse(idx1["condition_consistency"][0]["keys_verified_identical"])

            # 2. Resume with disjoint models=["lstm"] -> LSTM runs, but condition MUST remain unverified
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                idx2 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 1)

            self.assertEqual(idx2["status_counts"], {"failed": 1, "completed": 1})
            cond = idx2["condition_consistency"][0]
            self.assertFalse(cond["keys_verified_identical"])
            self.assertEqual(cond["key_verification_status"], "failed_or_incomplete")
            self.assertEqual(cond["verified_model_seed_count"], 1)
            self.assertEqual(cond["expected_model_seed_count"], 2)

            disk_idx = json.loads((out_dir / "experiment_index.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_idx["status_counts"], {"failed": 1, "completed": 1})
            self.assertFalse(disk_idx["condition_consistency"][0]["keys_verified_identical"])
            self.assertEqual(disk_idx["condition_consistency"][0]["key_verification_status"], "failed_or_incomplete")
            self.assertEqual(disk_idx["condition_consistency"][0]["verified_model_seed_count"], 1)
            self.assertEqual(disk_idx["condition_consistency"][0]["expected_model_seed_count"], 2)

    def test_disjoint_resume_rejects_missing_corrupted_sibling_artifacts_and_config_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "sibling_artifact_checks_out"

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=True,
                )

            cnn_dir = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            manifest_path = cnn_dir / "run_manifest.json"
            hist_path = cnn_dir / "history.json"
            ckpt_path = cnn_dir / "checkpoint.keras"
            orig_manifest = manifest_path.read_text(encoding="utf-8")
            orig_hist = hist_path.read_text(encoding="utf-8")
            orig_ckpt = ckpt_path.read_bytes()

            def _assert_disjoint_lstm_rejected(*, config=None, save_checkpoints=True):
                with (
                    patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as m_train,
                    self.assertRaises(ValueError),
                ):
                    run_dl_experiment_matrix(
                        dataset_path=csv_path,
                        output_dir=out_dir,
                        config=config,
                        availabilities=[0.9],
                        imputations=["mean"],
                        models=["lstm"],
                        mask_seed=42,
                        run_seeds=[42],
                        save_checkpoints=save_checkpoints,
                        resume=True,
                    )
                self.assertEqual(m_train.call_count, 0)

            # 1. Missing sibling manifest
            manifest_path.unlink()
            _assert_disjoint_lstm_rejected()
            manifest_path.write_text(orig_manifest, encoding="utf-8")

            # 2. Corrupted sibling manifest
            manifest_path.write_text("{corrupt", encoding="utf-8")
            _assert_disjoint_lstm_rejected()
            manifest_path.write_text(orig_manifest, encoding="utf-8")

            # 3. Missing sibling history.json
            hist_path.unlink()
            _assert_disjoint_lstm_rejected()
            hist_path.write_text(orig_hist, encoding="utf-8")

            # 4. Missing sibling checkpoint.keras (even when new call passes save_checkpoints=False)
            ckpt_path.unlink()
            _assert_disjoint_lstm_rejected(save_checkpoints=False)
            ckpt_path.write_bytes(orig_ckpt)

            # 5. Condition-configuration mismatch on omitted sibling (different split fractions)
            _assert_disjoint_lstm_rejected(
                config={
                    "models": {
                        "split": {
                            "train_fraction": 0.60,
                            "val_fraction": 0.20,
                            "test_fraction": 0.20,
                        }
                    }
                }
            )

    def test_seed_disjoint_resume_and_reverse_failure_plus_fallback_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )

            # A. Seed-disjoint incremental resume: run_seeds=[42] then run_seeds=[7] with resume=True
            seed_dir = Path(tmpdir) / "seed_disjoint_out"
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=seed_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                idx_seed = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=seed_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[7],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 2)

            cond_seed = idx_seed["condition_consistency"][0]
            self.assertTrue(cond_seed["keys_verified_identical"])
            self.assertEqual(cond_seed["key_verification_status"], "verified")
            self.assertEqual(cond_seed["verified_model_seed_count"], 2)
            self.assertEqual(cond_seed["expected_model_seed_count"], 2)
            self.assertEqual(idx_seed["total_cells"], 2)
            self.assertEqual(sorted(idx_seed["run_seeds"]), [7, 42])

            # B. Reverse order: CNN completes first, then disjoint LSTM fails with fail_fast=False
            rev_dir = Path(tmpdir) / "reverse_fail_out"
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=rev_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )

            with patch("src.models.runner.train_deep_learning_model", side_effect=RuntimeError("LSTM boom")):
                idx_rev = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=rev_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                    resume=True,
                )
            self.assertEqual(idx_rev["status_counts"], {"completed": 1, "failed": 1})
            cond_rev = idx_rev["condition_consistency"][0]
            self.assertFalse(cond_rev["keys_verified_identical"])
            self.assertEqual(cond_rev["key_verification_status"], "failed_or_incomplete")
            self.assertEqual(cond_rev["verified_model_seed_count"], 1)
            self.assertEqual(cond_rev["expected_model_seed_count"], 2)

            # C. Fallback failure manifest (no base_manifest / no run_manifest.json on disk)
            # retains structured identity for sibling inspection and index merging.
            fb_dir = Path(tmpdir) / "fallback_fail_out"
            with patch(
                "src.models.runner._execute_prepared_cell",
                side_effect=RuntimeError("Pre-manifest failure"),
            ):
                idx_fb1 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=fb_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                )
            fb_cell = idx_fb1["cells"][0]
            self.assertEqual(fb_cell["status"], "failed")
            self.assertEqual(fb_cell["model"], "cnn")
            self.assertEqual(fb_cell["imputation"], "mean")
            self.assertEqual(fb_cell["availability"], 0.9)
            self.assertEqual(fb_cell["mask_seed"], 42)
            self.assertEqual(fb_cell["run_seed"], 42)

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch(
                    "src.models.runner.predict_original_units",
                    side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32),
                ),
            ):
                idx_fb2 = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=fb_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    fail_fast=False,
                    resume=True,
                )
            self.assertEqual(idx_fb2["status_counts"], {"failed": 1, "completed": 1})
            cond_fb = idx_fb2["condition_consistency"][0]
            self.assertFalse(cond_fb["keys_verified_identical"])
            self.assertEqual(cond_fb["key_verification_status"], "failed_or_incomplete")
            self.assertEqual(cond_fb["verified_model_seed_count"], 1)
            self.assertEqual(cond_fb["expected_model_seed_count"], 2)

    def test_corrupted_artifacts_and_failed_overwrite_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(
                tmpdir, n_hours=100, sensors=("S1", "S2", "S3", "S4", "S5", "S6")
            )
            out_dir = Path(tmpdir) / "corrupt_out"

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=True,
                )

            cell_dir = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            preds_path = cell_dir / "predictions.csv"
            hist_path = cell_dir / "history.json"
            ckpt_path = cell_dir / "checkpoint.keras"
            manifest_path = cell_dir / "run_manifest.json"

            # 1. Missing checkpoint when save_checkpoints=True rejects resume
            ckpt_bytes = ckpt_path.read_bytes()
            ckpt_path.unlink()
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path, output_dir=out_dir, availabilities=[0.9],
                    imputations=["mean"], models=["cnn"], mask_seed=42, run_seeds=[42],
                    save_checkpoints=True, resume=True,
                )
            ckpt_path.write_bytes(ckpt_bytes)

            # 2. Truncated predictions.csv rejects resume
            orig_preds = preds_path.read_text(encoding="utf-8")
            preds_path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path, output_dir=out_dir, availabilities=[0.9],
                    imputations=["mean"], models=["cnn"], mask_seed=42, run_seeds=[42],
                    save_checkpoints=True, resume=True,
                )
            preds_path.write_text(orig_preds, encoding="utf-8")

            # 3. Missing history.json rejects resume
            orig_hist = hist_path.read_text(encoding="utf-8")
            hist_path.unlink()
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path, output_dir=out_dir, availabilities=[0.9],
                    imputations=["mean"], models=["cnn"], mask_seed=42, run_seeds=[42],
                    save_checkpoints=True, resume=True,
                )
            hist_path.write_text(orig_hist, encoding="utf-8")

            # 4. Failed overwrite removes stale predictions/history/checkpoint alongside failed manifest
            with patch("src.models.runner.train_deep_learning_model", side_effect=RuntimeError("Overwrite boom")):
                fail_idx = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=True,
                    overwrite=True,
                    fail_fast=False,
                )
            self.assertEqual(fail_idx["status_counts"], {"failed": 1})
            self.assertFalse(preds_path.exists())
            self.assertFalse(hist_path.exists())
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8"))["status"], "failed")

            # 5. Corrupted manifest rejects resume
            manifest_path.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path, output_dir=out_dir, availabilities=[0.9],
                    imputations=["mean"], models=["cnn"], mask_seed=42, run_seeds=[42],
                    save_checkpoints=True, resume=True,
                )

    def test_duplicate_empty_selectors_and_cli_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path, _ = self._save_temp_panel_csv(tmpdir, n_hours=30, sensors=("S1",))
            out_dir = Path(tmpdir) / "bad_sel_out"

            for bad_kwargs in [
                {"availabilities": []},
                {"imputations": []},
                {"models": []},
                {"run_seeds": []},
                {"models": ["cnn", "cnn"]},
                {"run_seeds": [42, 42]},
                {"availabilities": [0.9, 0.90]},
                {"availabilities": [1.5]},
            ]:
                with self.assertRaises(ValueError):
                    run_dl_experiment_matrix(
                        dataset_path=csv_path,
                        output_dir=out_dir,
                        **bad_kwargs,  # type: ignore[arg-type]
                    )

        # CLI rejects --smoke + --dataset, invalid epochs/batch-size/availabilities/split-fractions/duplicates
        for bad_argv in [
            ["--smoke", "--dataset", "data/synthetic/synthetic_pm25_90d.csv"],
            ["--smoke", "--epochs", "0"],
            ["--smoke", "--batch-size", "0"],
            ["--smoke", "--availabilities", "1.5"],
            ["--smoke", "--models", "cnn", "cnn"],
            ["--smoke", "--split-fractions", "0.5", "0.2", "0.2"],
        ]:
            with self.assertRaises(SystemExit) as ctx:
                cli_main(bad_argv)
            self.assertNotEqual(ctx.exception.code, 0)

        # Valid --split-fractions and --boundary-mode apply cleanly in CLI
        with tempfile.TemporaryDirectory() as tmpdir:
            cli_dir = Path(tmpdir) / "cli_splits"
            rc = cli_main([
                "--smoke",
                "--output-dir", str(cli_dir),
                "--split-fractions", "0.60", "0.15", "0.25",
                "--boundary-mode", "global_timestamp",
            ])
            self.assertEqual(rc, 0)
            manifest = json.loads(
                (cli_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(manifest["configuration"]["split"]["test_fraction"], 0.25)
            self.assertEqual(manifest["configuration"]["split"]["boundary_mode"], "global_timestamp")


class TestWidePm25DataAdapter(unittest.TestCase):
    """Tests for Member 4's wide-to-canonical PM2.5 adapter and runner integration."""

    @staticmethod
    def _make_wide_panel(
        *,
        n_hours: int = 36,
        sensors: tuple[str, ...] = ("24481", "27709"),
    ) -> pd.DataFrame:
        ts = pd.date_range("2024-01-01T00:00:00Z", periods=n_hours, freq="1h")
        rows: list[dict[str, object]] = []
        for s_idx, sid in enumerate(sensors):
            aqms = f"172{2 + s_idx}"
            for h_idx, t in enumerate(ts):
                a_val = float(10.0 + 2.0 * s_idx + 0.5 * h_idx)
                b_val = float(12.0 + 2.0 * s_idx + 0.5 * h_idx)
                rows.append(
                    {
                        "timestamp": t,
                        "sensor_id": sid,
                        "sensor_name": f"Sensor_{sid}",
                        "aqms_id": aqms,
                        "aqms_source_station_id": aqms,
                        "pm25_atm_a": a_val,
                        "pm25_atm_b": b_val,
                        "pm25_cf_1_a": a_val + 1.0,
                        "pm25_cf_1_b": b_val + 1.0,
                        "pm25_atm_a_observed": True,
                        "pm25_atm_b_observed": True,
                        "pm25_cf_1_a_observed": True,
                        "pm25_cf_1_b_observed": True,
                        "pm25_atm_ab_diff": a_val - b_val,
                        "pm25_cf_1_ab_diff": a_val - b_val,
                        "temperature_c": -5.0 + 0.1 * h_idx,
                        "relative_humidity_pct": 65.0,
                        "wind_speed_mps": 3.5,
                        "wind_direction_deg": 240.0,
                        "aqms_temp_flag": None,
                        "aqms_rh_flag": None,
                        "aqms_wsp_flag": None,
                        "aqms_wdr_flag": None,
                        "latitude": 53.5 + 0.01 * s_idx,
                        "longitude": -113.5 - 0.01 * s_idx,
                        "altitude_m": 670.0,
                    }
                )
        df = pd.DataFrame(rows)
        df["sensor_id"] = df["sensor_id"].astype("string")
        df["aqms_id"] = df["aqms_id"].astype("string")
        return df

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, **kwargs):
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.1], "val_loss": [0.12]},
            "epochs_trained": 1,
            "early_stopping_applied": True,
            "batch_size": 16,
            "effective_seed": int(kwargs.get("run_seed") or 42),
            "scaler_state": {"feature_names": list(DEFAULT_SEQUENCE_FEATURES), "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "apply_duan_smearing": False, "smearing_factor": 1.0},
            "split_counts": {"train": 1, "validation": 1, "test": 1},
            "duan_smearing_factor": None,
        }

    def test_valid_dual_channel_averaging_missing_invalid_and_dtypes(self) -> None:
        df = self._make_wide_panel(n_hours=6, sensors=("27709", "24481"))
        # Row 0 (sensor 27709, h=0): valid dual channel (10.0, 12.0 -> 11.0)
        # Row 1 (sensor 27709, h=1): missing A channel
        df.loc[1, "pm25_atm_a"] = np.nan
        df.loc[1, "pm25_atm_a_observed"] = False
        # Row 2 (sensor 27709, h=2): missing B channel
        df.loc[2, "pm25_atm_b"] = np.nan
        df.loc[2, "pm25_atm_b_observed"] = False
        # Row 3 (sensor 27709, h=3): both channels missing
        df.loc[3, "pm25_atm_a"] = np.nan
        df.loc[3, "pm25_atm_b"] = np.nan
        df.loc[3, "pm25_atm_a_observed"] = False
        df.loc[3, "pm25_atm_b_observed"] = False
        # Row 4 (sensor 27709, h=4): negative channel value (consistent True flag, invalid PM2.5)
        df.loc[4, "pm25_atm_a"] = -2.5
        # Row 5 (sensor 27709, h=5): +inf channel value (consistent True flag, invalid PM2.5)
        df.loc[5, "pm25_atm_b"] = np.inf

        # Reverse row order to verify deterministic sort without mutating original input
        shuffled = df.iloc[::-1].copy()
        shuffled_snapshot = shuffled.copy(deep=True)

        out = adapt_wide_pm25_to_canonical(shuffled)

        # Input preserved without mutation
        pd.testing.assert_frame_equal(shuffled, shuffled_snapshot)

        # Exact 12 canonical columns, row count, and deterministic sort (24481 before 27709)
        self.assertEqual(tuple(out.columns), CANONICAL_COLUMNS)
        self.assertEqual(len(out), len(df))
        self.assertEqual(out["sensor_id"].iloc[:6].tolist(), ["24481"] * 6)
        self.assertEqual(out["sensor_id"].iloc[6:].tolist(), ["27709"] * 6)
        self.assertIsInstance(out["timestamp"].dtype, pd.DatetimeTZDtype)
        self.assertEqual(str(out["timestamp"].dt.tz), "UTC")
        self.assertIsInstance(out["sensor_id"].dtype, pd.StringDtype)
        self.assertIsInstance(out["aqms_id"].dtype, pd.StringDtype)
        self.assertTrue(pd.api.types.is_bool_dtype(out["pm25_observed"]))
        self.assertTrue(pd.api.types.is_float_dtype(out["pm25"]))
        validate_processed_data(out, stage="raw", allow_extra_columns=False)

        s27709 = out[out["sensor_id"] == "27709"].reset_index(drop=True)
        # h=0 valid average: (10 + 12) / 2 = 11.0
        self.assertTrue(bool(s27709.loc[0, "pm25_observed"]))
        self.assertAlmostEqual(float(s27709.loc[0, "pm25"]), 11.0)
        # h=1..5: missing A, missing B, both missing, negative, inf -> all (NaN, False)
        for idx in (1, 2, 3, 4, 5):
            self.assertFalse(bool(s27709.loc[idx, "pm25_observed"]))
            self.assertTrue(np.isnan(s27709.loc[idx, "pm25"]))

        # Double-adaptation is explicitly refused
        with self.assertRaises(SchemaValidationError):
            adapt_wide_pm25_to_canonical(out)

    def test_adapter_rejects_flag_mismatch_missing_cols_and_unapproved_rules(self) -> None:
        base = self._make_wide_panel(n_hours=4, sensors=("27709",))

        # Flag True on NaN value -> reject
        bad1 = base.copy()
        bad1.loc[0, "pm25_atm_a"] = np.nan
        with self.assertRaises(SchemaValidationError):
            adapt_wide_pm25_to_canonical(bad1)

        # Flag False on present numeric value -> reject
        bad2 = base.copy()
        bad2.loc[1, "pm25_atm_b_observed"] = False
        with self.assertRaises(SchemaValidationError):
            adapt_wide_pm25_to_canonical(bad2)

        # Missing required wide column -> reject
        bad3 = base.drop(columns=["pm25_atm_b"])
        with self.assertRaises(SchemaValidationError):
            adapt_wide_pm25_to_canonical(bad3)

        # Unapproved channel/fallback/QC rules -> reject cleanly
        with self.assertRaises(ValueError):
            adapt_wide_pm25_to_canonical(base, config={"models": {"data_adapter": {"channel_rule": "atm_either"}}})
        with self.assertRaises(ValueError):
            adapt_wide_pm25_to_canonical(base, config={"models": {"data_adapter": {"dual_channel_required": False}}})
        with self.assertRaises(ValueError):
            adapt_wide_pm25_to_canonical(base, config={"models": {"data_adapter": {"ab_qc_applied": True}}})

    def test_runner_supports_wide_and_canonical_with_single_adaptation_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Existing canonical synthetic CSV remains unchanged (adapter_applied=False)
            syn_df, syn_prov = load_canonical_or_wide_dataset("data/synthetic/synthetic_pm25_90d.csv")
            self.assertEqual(tuple(syn_df.columns), CANONICAL_COLUMNS)
            self.assertFalse(syn_prov["adapter_applied"])
            self.assertEqual(syn_prov["dataset_format"], "canonical_12col")
            self.assertFalse(syn_prov["ab_qc_applied"])

            # 2. Wide CSV passed to runner: adapted once before masking, provenance recorded, original wide CSV untouched
            wide_df = self._make_wide_panel(n_hours=36, sensors=("24481", "27709"))
            wide_csv = tmp / "wide_sample.csv"
            wide_df.to_csv(wide_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            original_wide_bytes = wide_csv.read_bytes()

            out_dir = tmp / "wide_run_out"
            with (
                patch("src.models.data_adapter.adapt_wide_pm25_to_canonical", wraps=adapt_wide_pm25_to_canonical) as inner_spy,
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.full((len(X_sub),), 10.0, dtype=np.float32)),
            ):
                idx_payload = run_dl_experiment_matrix(
                    dataset_path=wide_csv,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                self.assertEqual(inner_spy.call_count, 1)

            # Original wide CSV untouched
            self.assertEqual(wide_csv.read_bytes(), original_wide_bytes)

            # Check provenance in both experiment_index.json and cell run_manifest.json
            self.assertFalse(idx_payload["is_synthetic"])
            idx_adapter = idx_payload["data_adapter"]
            self.assertTrue(idx_adapter["adapter_applied"])
            self.assertEqual(idx_adapter["dataset_format"], "wide_pm25")
            self.assertEqual(idx_adapter["channel_rule"], DEFAULT_CHANNEL_RULE)
            self.assertTrue(idx_adapter["dual_channel_required"])
            self.assertFalse(idx_adapter["ab_qc_applied"])

            cell_dir = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
            manifest = json.loads((cell_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["data_adapter"], idx_adapter)
            self.assertEqual(manifest["configuration"]["data_adapter"], idx_adapter)
            self.assertTrue(
                any("atm_ab_mean_both" in item for item in manifest["reproduction_assumptions"])
            )

            # Verify y_true in predictions matches exact ATM channel mean (not CF_1, not corrupted)
            preds_df = pd.read_csv(cell_dir / "predictions.csv", dtype={"sensor_id": "string"})
            preds_df["target_timestamp"] = pd.to_datetime(preds_df["target_timestamp"], utc=True)
            expected_canonical = adapt_wide_pm25_to_canonical(wide_df)
            merged = preds_df.merge(
                expected_canonical,
                left_on=["sensor_id", "target_timestamp"],
                right_on=["sensor_id", "timestamp"],
                how="left",
            )
            np.testing.assert_allclose(merged["y_true"].to_numpy(), merged["pm25"].to_numpy(), rtol=1e-5)

            # Verify resume works cleanly on wide run manifests
            with (
                patch("src.models.data_adapter.adapt_wide_pm25_to_canonical", wraps=adapt_wide_pm25_to_canonical),
                patch("src.models.runner.train_deep_learning_model", side_effect=AssertionError("Should not retrain on resume")),
            ):
                resumed_idx = run_dl_experiment_matrix(
                    dataset_path=wide_csv,
                    output_dir=out_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
            self.assertEqual(resumed_idx["cells"][0]["runner_action"], "resumed_skipped")


class TestRunnerTimezoneAndResumeSerialization(unittest.TestCase):
    """Regression tests for non-UTC ISO-8601 CSV serialization, DST offsets, and resume."""

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, **kwargs):
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.1], "val_loss": [0.11]},
            "epochs_trained": 1,
            "early_stopping_applied": True,
            "batch_size": 16,
            "effective_seed": int(kwargs.get("run_seed") or 42),
            "scaler_state": {"feature_names": list(DEFAULT_SEQUENCE_FEATURES), "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "apply_duan_smearing": False, "smearing_factor": 1.0},
            "split_counts": {"train": 1, "validation": 1, "test": 1},
            "duan_smearing_factor": None,
        }

    def test_atomic_write_csv_formats_utc_z_edmonton_dst_and_rejects_naive(self) -> None:
        utc_ts = pd.date_range("2024-03-10T07:00:00Z", periods=4, freq="1h")
        edm_ts = utc_ts.tz_convert("America/Edmonton")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. UTC timestamps serialize identically as YYYY-MM-DDTHH:MM:SSZ (preserving NaT)
            utc_df = pd.DataFrame(
                {
                    "sensor_id": pd.Series(["S1", "S1", "S1", "S1"], dtype="string"),
                    "timestamp": pd.Series([utc_ts[0], pd.NaT, utc_ts[2], utc_ts[3]]),
                    "target_timestamp": pd.Series(utc_ts),
                    "y_pred": [1.0, 2.0, 3.0, 4.0],
                }
            )
            utc_snapshot = utc_df.copy(deep=True)
            utc_csv = tmp / "utc.csv"
            _atomic_write_csv(utc_df, utc_csv)
            pd.testing.assert_frame_equal(utc_df, utc_snapshot)

            utc_read = pd.read_csv(utc_csv, dtype={"timestamp": "string", "target_timestamp": "string"})
            self.assertEqual(utc_read["target_timestamp"].iloc[0], "2024-03-10T07:00:00Z")
            self.assertEqual(utc_read["target_timestamp"].iloc[2], "2024-03-10T09:00:00Z")
            self.assertTrue(pd.isna(utc_read["timestamp"].iloc[1]))

            # 2. Non-UTC America/Edmonton preserves actual DST offsets (-07:00 and -06:00), never Z
            edm_df = pd.DataFrame(
                {
                    "sensor_id": pd.Series(["S1", "S1", "S1", "S1"], dtype="string"),
                    "timestamp": pd.Series(edm_ts),
                    "target_timestamp": pd.Series(edm_ts),
                    "y_pred": [1.0, 2.0, 3.0, 4.0],
                }
            )
            edm_snapshot = edm_df.copy(deep=True)
            edm_csv = tmp / "edmonton_dst.csv"
            _atomic_write_csv(edm_df, edm_csv)
            pd.testing.assert_frame_equal(edm_df, edm_snapshot)

            edm_read = pd.read_csv(edm_csv, dtype={"target_timestamp": "string"})
            ts_strings = edm_read["target_timestamp"].tolist()
            self.assertEqual(
                ts_strings,
                [
                    "2024-03-10T00:00:00-07:00",
                    "2024-03-10T01:00:00-07:00",
                    "2024-03-10T03:00:00-06:00",
                    "2024-03-10T04:00:00-06:00",
                ],
            )
            self.assertFalse(any(s.endswith("Z") for s in ts_strings))
            roundtrip_utc = pd.to_datetime(edm_read["target_timestamp"], utc=True)
            self.assertTrue(roundtrip_utc.equals(pd.Series(utc_ts)))

            # 3. Timezone-naive datetime columns are rejected cleanly
            naive_df = pd.DataFrame(
                {
                    "sensor_id": pd.Series(["S1", "S1"], dtype="string"),
                    "target_timestamp": pd.date_range("2024-03-10T00:00:00", periods=2, freq="1h"),
                }
            )
            with self.assertRaises(ValueError):
                _atomic_write_csv(naive_df, tmp / "naive.csv")

            # 4. _keys_equal matches equivalent instants across UTC & Edmonton and rejects naive
            key_utc = pd.DataFrame({"sensor_id": ["S1"] * 4, "target_timestamp": pd.Series(utc_ts)})
            key_edm = pd.DataFrame({"sensor_id": ["S1"] * 4, "target_timestamp": pd.Series(edm_ts)})
            key_naive = pd.DataFrame(
                {
                    "sensor_id": ["S1"] * 4,
                    "target_timestamp": pd.Series(utc_ts.tz_localize(None)),
                }
            )
            self.assertTrue(_keys_equal(key_utc, key_edm))
            self.assertFalse(_keys_equal(key_utc, key_naive))
            self.assertFalse(_keys_equal(key_naive, key_naive))

    def test_non_utc_edmonton_dst_run_and_resume_round_trip(self) -> None:
        # 144 hours spanning 2024-03-04T18:00Z .. 2024-03-10T17:00Z with 6 sensors
        # so the 20% test split (2024-03-09T18:00Z .. 2024-03-10T17:00Z) reliably contains
        # both MST (-07:00) and MDT (-06:00) after the 2024-03-10 02:00 DST jump.
        panel = _make_panel(
            n_hours=144,
            sensors=("S1", "S2", "S3", "S4", "S5", "S6"),
            start="2024-03-04T18:00:00Z",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "dst_panel.csv"
            panel.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            out_dir = tmp / "edmonton_out"
            edm_cfg = {"data": {"timezone": "America/Edmonton"}}

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.full((len(X_sub),), 10.0, dtype=np.float32)),
            ):
                # Step 1: Run CNN only
                first_idx = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    config=edm_cfg,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                )
                self.assertEqual(mock_train.call_count, 1)
                self.assertEqual(first_idx["status_counts"], {"completed": 1})

                cnn_csv = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "predictions.csv"
                cnn_raw = pd.read_csv(
                    cnn_csv,
                    dtype={"sensor_id": "string", "timestamp": "string", "target_timestamp": "string"},
                )
                target_strs = cnn_raw["target_timestamp"].tolist()
                self.assertTrue(any(s.endswith("-07:00") for s in target_strs))
                self.assertTrue(any(s.endswith("-06:00") for s in target_strs))
                self.assertFalse(any(s.endswith("Z") for s in target_strs))

                # Round-trip instants must match raw_df ground truth exactly
                cnn_raw["target_ts_utc"] = pd.to_datetime(cnn_raw["target_timestamp"], utc=True)
                joined = cnn_raw.merge(
                    panel[["sensor_id", "timestamp", "pm25"]],
                    left_on=["sensor_id", "target_ts_utc"],
                    right_on=["sensor_id", "timestamp"],
                    how="left",
                )
                np.testing.assert_allclose(joined["y_true"].to_numpy(), joined["pm25"].to_numpy(), atol=1e-5)

                # Step 2: Resume CNN + execute LSTM under America/Edmonton
                resumed_idx = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    config=edm_cfg,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 2)  # Only LSTM trained
                by_model = {c["model"]: c for c in resumed_idx["cells"]}
                self.assertEqual(by_model["cnn"]["runner_action"], "resumed_skipped")
                self.assertEqual(by_model["lstm"]["runner_action"], "executed")
                self.assertTrue(resumed_idx["condition_consistency"][0]["keys_verified_identical"])
                self.assertEqual(resumed_idx["condition_consistency"][0]["key_verification_status"], "verified")

                lstm_csv = out_dir / "avail_0.9" / "mask_42" / "imp_mean" / "model_lstm" / "seed_42" / "predictions.csv"
                lstm_raw = pd.read_csv(
                    lstm_csv,
                    dtype={"sensor_id": "string", "timestamp": "string", "target_timestamp": "string"},
                )
                self.assertEqual(cnn_raw["target_timestamp"].tolist(), lstm_raw["target_timestamp"].tolist())

            # Step 3: Naive or malformed saved timestamps reject resume cleanly
            corrupted = cnn_raw.drop(columns=["target_ts_utc"]).copy()
            corrupted.loc[0, "target_timestamp"] = "2024-03-10T01:00:00"  # Naive string
            corrupted.to_csv(cnn_csv, index=False)
            with self.assertRaises(ValueError):
                run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_dir,
                    config=edm_cfg,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    mask_seed=42,
                    run_seeds=[42],
                    save_checkpoints=False,
                    resume=True,
                )


class TestConfigValidationAndSeedPrecedence(unittest.TestCase):
    """Regression tests for post-merge config validation and explicit seed precedence."""

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, **kwargs):
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.1], "val_loss": [0.11]},
            "epochs_trained": 1,
            "early_stopping_applied": True,
            "batch_size": 16,
            "effective_seed": _resolve_seed(config, kwargs.get("run_seed")),
            "scaler_state": {"feature_names": list(DEFAULT_SEQUENCE_FEATURES), "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "apply_duan_smearing": False, "smearing_factor": 1.0},
            "split_counts": {"train": 1, "validation": 1, "test": 1},
            "duan_smearing_factor": None,
        }

    def test_runner_does_not_import_private_deep_merge(self) -> None:
        runner_src = (get_project_root() / "src" / "models" / "runner.py").read_text(encoding="utf-8")
        tree = ast.parse(runner_src)
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported_names.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.name)
        self.assertNotIn("_deep_merge", imported_names)

    def test_post_merge_validation_rejects_invalid_data_model_and_seed_overrides(self) -> None:
        invalid_overrides = [
            # Invalid data overrides (must trigger validate_data_config -> ConfigError)
            {"data": {"timezone": "Invalid/Timezone_Name"}},
            {"data": {"start": "2025-01-02T00:00:00Z", "end_exclusive": "2024-01-01T00:00:00Z"}},
            {"data": {"synthetic": {"days": 0}}},
            # Invalid model split / adapter / sequence / selector overrides
            {"models": {"split": {"train_fraction": 0.9, "val_fraction": 0.2, "test_fraction": 0.2}}},
            {"models": {"data_adapter": {"channel_rule": "atm_either"}}},
            {"models": {"data_adapter": {"dual_channel_required": False}}},
            {"models": {"data_adapter": {"ab_qc_applied": True}}},
            {"models": {"sequence": {"lookback_hours": 0}}},
            # Invalid seeds: negative, boolean, string, empty list, duplicate list
            {"project": {"seed": -1}},
            {"missingness": {"seed": True}},
            {"models": {"seed": -3}},
            {"models": {"seed": False}},
            {"models": {"seed": "42"}},
            {"models": {"experiment": {"mask_seed": -2}}},
            {"models": {"experiment": {"run_seeds": []}}},
            {"models": {"experiment": {"run_seeds": [True]}}},
            {"models": {"experiment": {"run_seeds": [7, -1]}}},
            {"models": {"experiment": {"run_seeds": [7, 7]}}},
        ]
        for bad_ovr in invalid_overrides:
            with self.subTest(bad_ovr=bad_ovr):
                with self.assertRaises(ConfigError):
                    load_experiment_config(overrides=bad_ovr)

    def test_explicit_seed_precedence_and_inheritance(self) -> None:
        # 1. Default merged config inherits project.seed / missingness.seed -> (42, [42])
        cfg_default = load_experiment_config()
        self.assertEqual(resolve_mask_seed(cfg_default), (42, "missingness.seed"))
        self.assertEqual(resolve_run_seeds(cfg_default), ([42], "project.seed"))
        self.assertEqual(_resolve_seed(cfg_default, None), 42)

        # 2. project.seed alone controls inherited mask & training seeds when missingness.seed is null
        cfg_proj = load_experiment_config(
            overrides={"project": {"seed": 99}, "missingness": {"seed": None}}
        )
        self.assertEqual(resolve_mask_seed(cfg_proj), (99, "project.seed"))
        self.assertEqual(resolve_run_seeds(cfg_proj), ([99], "project.seed"))
        self.assertEqual(_resolve_seed(cfg_proj, None), 99)

        # 3. missingness.seed alone changes mask seed without altering training seed
        cfg_miss = load_experiment_config(overrides={"missingness": {"seed": 88}})
        self.assertEqual(resolve_mask_seed(cfg_miss), (88, "missingness.seed"))
        self.assertEqual(resolve_run_seeds(cfg_miss), ([42], "project.seed"))

        # 4. models.seed alone changes training seed without altering mask seed
        cfg_mod = load_experiment_config(overrides={"models": {"seed": 77}})
        self.assertEqual(resolve_mask_seed(cfg_mod), (42, "missingness.seed"))
        self.assertEqual(resolve_run_seeds(cfg_mod), ([77], "models.seed"))
        self.assertEqual(_resolve_seed(cfg_mod, None), 77)

        # 5. models.experiment.{mask_seed, run_seeds} override lower-priority YAML tiers
        cfg_exp = load_experiment_config(
            overrides={
                "project": {"seed": 11},
                "missingness": {"seed": 22},
                "models": {"seed": 33, "experiment": {"mask_seed": 55, "run_seeds": [66, 67]}},
            }
        )
        self.assertEqual(resolve_mask_seed(cfg_exp), (55, "models.experiment.mask_seed"))
        self.assertEqual(resolve_run_seeds(cfg_exp), ([66, 67], "models.experiment.run_seeds"))

        # 6. Explicit API/CLI arguments override all YAML settings
        self.assertEqual(resolve_mask_seed(cfg_exp, explicit_mask_seed=101), (101, "explicit_argument"))
        self.assertEqual(resolve_run_seeds(cfg_exp, explicit_run_seeds=[202]), ([202], "explicit_argument"))

        # 7. Direct _resolve_seed follows run_seed > models.seed > project.seed > YAML > 42 (ignoring flat config["seed"])
        self.assertEqual(_resolve_seed({"models": {"seed": 77}, "project": {"seed": 99}}, 5), 5)
        self.assertEqual(_resolve_seed({"models": {"seed": 77}, "project": {"seed": 99}}, None), 77)
        self.assertEqual(_resolve_seed({"models": {"seed": None}, "project": {"seed": 99}}, None), 99)
        self.assertEqual(_resolve_seed({"models": {"seed": None}, "project": {"seed": None}}, None), 42)
        self.assertEqual(_resolve_seed({"seed": 99, "project": {"seed": 17}}, None), 17)
        self.assertEqual(_resolve_seed({"seed": 99}, None), 42)
        for bad_seed in (-1, True, False, "42", 1.5):
            with self.assertRaises(ValueError):
                _resolve_seed({"models": {"seed": bad_seed}}, None)
            with self.assertRaises(ValueError):
                _resolve_seed(None, bad_seed)  # type: ignore[arg-type]

    def test_runner_and_cli_honor_and_record_resolved_seeds_without_shadowing(self) -> None:
        panel = _make_panel(n_hours=60, sensors=("S1", "S2", "S3", "S4", "S5", "S6"))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "seed_panel.csv"
            panel.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.full((len(X_sub),), 10.0, dtype=np.float32)),
            ):
                # Case A: models.seed=77 drives run_seed=77 while missingness.seed=88 drives mask_seed=88
                out_a = tmp / "run_a"
                idx_a = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=out_a,
                    config={"missingness": {"seed": 88}, "models": {"seed": 77}},
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    save_checkpoints=False,
                )
                self.assertEqual(idx_a["mask_seed"], 88)
                self.assertEqual(idx_a["run_seeds"], [77])
                self.assertEqual(idx_a["seed_provenance"]["mask_seed_source"], "missingness.seed")
                self.assertEqual(idx_a["seed_provenance"]["run_seed_source"], "models.seed")

                cell_a = out_a / "avail_0.9" / "mask_88" / "imp_mean" / "model_cnn" / "seed_77"
                manifest_a = json.loads((cell_a / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest_a["mask_seed"], 88)
                self.assertEqual(manifest_a["run_seed"], 77)
                self.assertEqual(manifest_a["seed_provenance"]["mask_seed_source"], "missingness.seed")
                self.assertEqual(manifest_a["seed_provenance"]["run_seed_source"], "models.seed")

                # Case B: CLI --mask-seed and --seeds override YAML config cleanly
                out_b = tmp / "run_b_cli"
                rc = cli_main([
                    "--dataset", str(csv_path),
                    "--output-dir", str(out_b),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--mask-seed", "105",
                    "--seeds", "205",
                    "--no-checkpoints",
                ])
                self.assertEqual(rc, 0)
                cli_manifest = json.loads(
                    (out_b / "avail_0.9" / "mask_105" / "imp_mean" / "model_cnn" / "seed_205" / "run_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(cli_manifest["mask_seed"], 105)
                self.assertEqual(cli_manifest["run_seed"], 205)
                self.assertEqual(cli_manifest["seed_provenance"]["mask_seed_source"], "explicit_argument")
                self.assertEqual(cli_manifest["seed_provenance"]["run_seed_source"], "explicit_argument")


class TestElapsedWarmupAndGlobalSplitBoundaries(unittest.TestCase):
    """Tests for elapsed-time warm-up, uncompressed global cutoffs, DST, and tz checks."""

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, **kwargs):
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.1], "val_loss": [0.11]},
            "epochs_trained": 1,
            "early_stopping_applied": True,
            "batch_size": 16,
            "effective_seed": int(kwargs.get("run_seed") or 42),
            "scaler_state": {"feature_names": list(DEFAULT_SEQUENCE_FEATURES), "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "apply_duan_smearing": False, "smearing_factor": 1.0},
            "split_counts": {"train": 1, "validation": 1, "test": 1},
            "duan_smearing_factor": None,
        }

    def test_shared_gap_in_first_24h_preserves_elapsed_warmup_boundary(self) -> None:
        raw_df = _make_panel(n_hours=100, sensors=("S1", "S2"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")

        # Shared 6-hour outage inside the initial 24-hour warm-up window (hours 5..10)
        warmup_gap = (raw_df["timestamp"] >= t0 + pd.Timedelta(hours=5)) & (
            raw_df["timestamp"] <= t0 + pd.Timedelta(hours=10)
        )
        gapped_df = raw_df.loc[~warmup_gap].copy()

        eligible = build_eligible_target_timestamps(
            gapped_df, lookback=24, horizon=1, frequency="1h"
        )
        self.assertEqual(eligible[0], t0 + pd.Timedelta(hours=24))
        self.assertEqual(eligible[-1], t0 + pd.Timedelta(hours=99))
        self.assertEqual(len(eligible), 76)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "warmup_gap.csv"
            gapped_df.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                idx = run_dl_experiment_matrix(
                    dataset_path=csv_path,
                    output_dir=tmp / "out",
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    save_checkpoints=False,
                )
            # First valid sequence starts after gap ends (h=11..34 -> target h=35),
            # while global cutoffs stay anchored to continuous 76h spine (h=77 train_max, h=84 test_min)
            bounds = idx["condition_consistency"][0]["split_boundaries"]
            self.assertEqual(pd.Timestamp(bounds["train_max"]), t0 + pd.Timedelta(hours=77))
            self.assertEqual(pd.Timestamp(bounds["test_min"]), t0 + pd.Timedelta(hours=84))

    def test_global_split_with_missing_timestamps_does_not_compress_cutoffs(self) -> None:
        raw_df = _make_panel(n_hours=100, sensors=("S1", "S2"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")

        # Continuous baseline cutoffs over h=24..99 (76 steps):
        # train = 54 (h=24..77), val = 6 (h=78..83), test = 16 (h=84..99)
        _, _, base_meta = build_sequences(raw_df, lookback=24, horizon=1)
        base_splits = assign_chronological_splits(base_meta)
        base_train_max = base_meta.loc[base_splits == "train", "target_timestamp"].max()
        base_test_min = base_meta.loc[base_splits == "test", "target_timestamp"].min()

        # Shared 10-hour mid-study gap across BOTH sensors (h=40..49)
        mid_gap = (raw_df["timestamp"] >= t0 + pd.Timedelta(hours=40)) & (
            raw_df["timestamp"] <= t0 + pd.Timedelta(hours=49)
        )
        gapped_df = raw_df.loc[~mid_gap].copy()
        _, _, gap_meta = build_sequences(gapped_df, lookback=24, horizon=1)

        # Without reference_timestamps, gapped metadata refuses silent compressed cutoffs
        with self.assertRaises(ValueError):
            assign_chronological_splits(gap_meta)

        # With continuous reference spine from study_start + 24h .. study_end,
        # cutoffs remain identical to the continuous baseline (never compressed!)
        ref_spine = build_eligible_target_timestamps(
            gapped_df, lookback=24, horizon=1, frequency="1h"
        )
        self.assertEqual(len(ref_spine), 76)
        gap_splits = assign_chronological_splits(
            gap_meta,
            config={"data": {"frequency": "1h"}},
            reference_timestamps=ref_spine,
        )
        self.assertEqual(
            gap_meta.loc[gap_splits == "train", "target_timestamp"].max(),
            base_train_max,
        )
        self.assertEqual(
            gap_meta.loc[gap_splits == "test", "target_timestamp"].min(),
            base_test_min,
        )

        # Gapped reference_timestamps itself is rejected rather than silently accepted
        incomplete_ref = ref_spine.delete([10, 11])
        with self.assertRaises(ValueError):
            assign_chronological_splits(
                gap_meta,
                config={"data": {"frequency": "1h"}},
                reference_timestamps=incomplete_ref,
            )

    def test_dst_spring_forward_and_fall_back_elapsed_continuity_and_splits(self) -> None:
        for label, start_iso in (
            ("spring_forward", "2024-03-08T18:00:00Z"),
            ("fall_back", "2024-11-01T18:00:00Z"),
        ):
            with self.subTest(transition=label):
                panel_utc = _make_panel(n_hours=120, sensors=("S1", "S2"), start=start_iso)
                panel_edm = panel_utc.copy()
                panel_edm["timestamp"] = panel_edm["timestamp"].dt.tz_convert("America/Edmonton")

                X_utc, y_utc, meta_utc = build_sequences(panel_utc, lookback=24, horizon=1)
                X_edm, y_edm, meta_edm = build_sequences(panel_edm, lookback=24, horizon=1)
                self.assertEqual(len(X_edm), 2 * 96)
                np.testing.assert_allclose(X_edm, X_utc)
                np.testing.assert_allclose(y_edm, y_utc)

                ref_utc = build_eligible_target_timestamps(panel_utc, lookback=24, horizon=1, frequency="1h")
                ref_edm = build_eligible_target_timestamps(panel_edm, lookback=24, horizon=1, frequency="1h")
                self.assertEqual(len(ref_edm), 96)
                self.assertEqual(str(ref_edm.tz), "America/Edmonton")
                self.assertTrue(ref_edm.tz_convert("UTC").equals(ref_utc))

                sp_utc = assign_chronological_splits(meta_utc, config={"data": {"frequency": "1h"}}, reference_timestamps=ref_utc)
                sp_edm = assign_chronological_splits(meta_edm, config={"data": {"frequency": "1h"}}, reference_timestamps=ref_edm)
                pd.testing.assert_series_equal(sp_edm, sp_utc)
                audit_edm = audit_split_temporal_separation(meta_edm, sp_edm)
                self.assertFalse(audit_edm["has_temporal_overlap"])

    def test_timezone_validation_rejects_naive_aware_mismatch_and_bad_refs(self) -> None:
        panel_utc = _make_panel(n_hours=48, sensors=("S1",))
        _, _, meta_utc = build_sequences(panel_utc, lookback=24, horizon=1)
        ref_utc = build_eligible_target_timestamps(panel_utc, lookback=24, horizon=1, frequency="1h")

        meta_edm = meta_utc.copy()
        for col in ("window_start_timestamp", "timestamp", "target_timestamp"):
            meta_edm[col] = meta_edm[col].dt.tz_convert("America/Edmonton")

        # Compatible instant comparison across different tz-aware zones succeeds with identical splits
        sp_cross_tz = assign_chronological_splits(meta_edm, reference_timestamps=ref_utc)
        sp_same_tz = assign_chronological_splits(meta_utc, reference_timestamps=ref_utc)
        pd.testing.assert_series_equal(sp_cross_tz, sp_same_tz)

        # Aware vs naive mismatches raise clear ValueError
        ref_naive = ref_utc.tz_localize(None)
        with self.assertRaises(ValueError):
            assign_chronological_splits(meta_utc, reference_timestamps=ref_naive)

        meta_naive = meta_utc.copy()
        meta_naive["target_timestamp"] = meta_naive["target_timestamp"].dt.tz_localize(None)
        with self.assertRaises(ValueError):
            assign_chronological_splits(meta_naive, reference_timestamps=ref_utc)

        # Both naive works consistently when continuous
        naive_splits = assign_chronological_splits(meta_naive, reference_timestamps=ref_naive)
        pd.testing.assert_series_equal(naive_splits, sp_same_tz)

        # Bad reference_timestamps inputs raise ValueError cleanly
        for bad_ref in (
            pd.DatetimeIndex([], dtype="datetime64[ns, UTC]"),
            ref_utc.insert(1, pd.NaT),
            ref_utc.append(ref_utc[:1]),
            [1, 2, 3],
            pd.date_range("2025-01-01T00:00:00Z", periods=10, freq="1h"),
        ):
            with self.assertRaises(ValueError):
                assign_chronological_splits(meta_utc, reference_timestamps=bad_ref)


class TestPerSensorRetentionAndSplitDiagnostics(unittest.TestCase):
    """Tests for Stage 4B per-sensor sequence retention, waterfall causes, and coverage gates."""

    @staticmethod
    def _mock_train_result(model_name, X, y, metadata, config=None, **kwargs):
        return {
            "model_name": model_name,
            "model": object(),
            "history": {"loss": [0.1], "val_loss": [0.11]},
            "epochs_trained": 1,
            "early_stopping_applied": True,
            "batch_size": 16,
            "effective_seed": int(kwargs.get("run_seed") or 42),
            "scaler_state": {"feature_names": list(DEFAULT_SEQUENCE_FEATURES), "mean": [0.0] * 8, "scale": [1.0] * 8},
            "target_state": {"pm25_target": "log1p", "apply_duan_smearing": False, "smearing_factor": 1.0},
            "split_counts": {"train": 1, "validation": 1, "test": 1},
            "duan_smearing_factor": None,
        }

    def test_waterfall_arithmetic_marginal_overlap_and_none_vs_imputation_causes(self) -> None:
        raw_df = _make_panel(n_hours=120, sensors=("S1", "S_SHORT", "S_MISS"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")

        # S_SHORT has only 20 hours (< 25 -> insufficient_lookback_or_horizon=True)
        drop_short = (raw_df["sensor_id"] == "S_SHORT") & (
            raw_df["timestamp"] >= t0 + pd.Timedelta(hours=20)
        )
        raw_df = raw_df.loc[~drop_short].copy()

        # S_MISS has 120 hours with all PM2.5 originally missing (0 valid sequences)
        s_miss_rows = raw_df["sensor_id"] == "S_MISS"
        raw_df.loc[s_miss_rows, "pm25"] = np.nan
        raw_df.loc[s_miss_rows, "pm25_observed"] = False

        # On S1: add a 1-hour raw timestamp gap (h=10), 1 originally missing PM2.5 (h=38),
        # and 1 meteorological NaN (h=100), leaving clean surviving sequences in h=63..69 & 95..100.
        raw_df = raw_df.loc[~((raw_df["sensor_id"] == "S1") & (raw_df["timestamp"] == t0 + pd.Timedelta(hours=10)))].copy()
        s1_orig_miss = (raw_df["sensor_id"] == "S1") & (raw_df["timestamp"] == t0 + pd.Timedelta(hours=38))
        raw_df.loc[s1_orig_miss, "pm25"] = np.nan
        raw_df.loc[s1_orig_miss, "pm25_observed"] = False
        raw_df.loc[(raw_df["sensor_id"] == "S1") & (raw_df["timestamp"] == t0 + pd.Timedelta(hours=100)), "wind_speed_mps"] = np.nan
        raw_df = raw_df.reset_index(drop=True)

        # Deterministic mask: artificially mask S1 target at h=70
        mask = raw_df[["sensor_id", "timestamp", "pm25_observed"]].copy()
        mask["artificially_masked"] = (mask["sensor_id"] == "S1") & (mask["timestamp"] == t0 + pd.Timedelta(hours=70))
        masked_df = apply_missing_mask(raw_df, mask)

        # 1) Mean imputation (retains all raw rows; target masked rejected cleanly)
        imp_cfg = load_config()
        imp_mean = impute_pm25(masked_df, method="mean", config=imp_cfg)
        X_m, _, meta_m = build_sequences(imp_mean, lookback=24, horizon=1, mask=mask)
        ret_mean = summarize_sequence_retention(raw_df, imp_mean, lookback=24, horizon=1, mask=mask)
        ref_spine = build_eligible_target_timestamps(raw_df, lookback=24, horizon=1, frequency="1h")
        splits_m = assign_chronological_splits(meta_m, reference_timestamps=ref_spine)
        split_diag = compute_per_sensor_split_diagnostics(
            raw_df=raw_df,
            imputed_df=imp_mean,
            metadata=meta_m,
            splits=splits_m,
            mask=mask,
            lookback=24,
            horizon=1,
            config=imp_cfg,
            reference_timestamps=ref_spine,
        )
        self.assertEqual(
            split_diag["network_coverage_summary"]["sensors_with_zero_sequences"],
            ["S_MISS", "S_SHORT"],
        )

        self.assertEqual(set(ret_mean.keys()), {"S1", "S_MISS", "S_SHORT"})
        self.assertEqual(ret_mean["S_SHORT"]["candidate_windows"], 0)
        self.assertIsNone(ret_mean["S_SHORT"]["retained_sequence_pct"])
        self.assertTrue(ret_mean["S_SHORT"]["insufficient_lookback_or_horizon"])
        self.assertEqual(ret_mean["S_MISS"]["candidate_windows"], 96)
        self.assertEqual(ret_mean["S_MISS"]["valid_sequences"], 0)
        self.assertEqual(ret_mean["S_MISS"]["retained_sequence_pct"], 0.0)

        for sid, entry in ret_mean.items():
            wf = entry["loss_waterfall_exclusive"]
            self.assertEqual(tuple(wf.keys()), WATERFALL_DROP_PRECEDENCE)
            self.assertEqual(sum(wf.values()), entry["candidate_windows"] - entry["valid_sequences"])
            self.assertEqual(entry["valid_sequences"], int((meta_m["sensor_id"] == sid).sum()))

        s1_m = ret_mean["S1"]
        # Gap at h=10 affects candidate targets h=24..34 (11 candidate windows after 24h warmup)
        self.assertEqual(s1_m["loss_causes_marginal"]["broken_hourly_continuity_raw_gap"], 11)
        self.assertEqual(s1_m["loss_causes_marginal"]["broken_hourly_continuity_dropped_rows"], 0)
        self.assertEqual(s1_m["loss_causes_marginal"]["target_artificially_masked"], 1)
        self.assertEqual(s1_m["loss_causes_marginal"]["target_originally_missing_pm25"], 1)
        self.assertEqual(s1_m["loss_waterfall_exclusive"]["dropped_target_artificially_masked"], 1)
        self.assertGreater(s1_m["loss_causes_marginal"]["lookback_meteorology_nan"], 0)

        # 2) No-imputation ("none"): drops missing/masked PM2.5 rows -> imputed_rows_present < raw_rows
        #    and breaks attribution shows under dropped_rows rather than target_artificially_masked.
        imp_none = impute_pm25(masked_df, method="none", config=imp_cfg)
        X_n, _, meta_n = build_sequences(imp_none, lookback=24, horizon=1, mask=mask)
        ret_none = summarize_sequence_retention(raw_df, imp_none, lookback=24, horizon=1, mask=mask)

        # S_MISS has 0 rows left in imp_none yet still appears in diagnostics!
        self.assertEqual(ret_none["S_MISS"]["imputed_rows_present"], 0)
        self.assertEqual(ret_none["S_MISS"]["valid_sequences"], 0)
        s1_n = ret_none["S1"]
        self.assertLess(s1_n["imputed_rows_present"], s1_n["raw_rows"])
        self.assertGreater(s1_n["loss_causes_marginal"]["broken_hourly_continuity_dropped_rows"], 0)
        self.assertEqual(sum(s1_n["loss_waterfall_exclusive"].values()), s1_n["candidate_windows"] - s1_n["valid_sequences"])
        self.assertEqual(s1_n["valid_sequences"], int((meta_n["sensor_id"] == "S1").sum()))
        self.assertEqual(len(X_m) >= len(X_n), True)

    def test_heavy_met_missingness_unequal_sensors_partial_warning_and_strict_gate(self) -> None:
        raw_df = _make_panel(n_hours=100, sensors=("S1", "S2", "S_NO_TEST", "S_MET_BAD"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")

        # S_NO_TEST stops at h=60 (excluded by global test boundary h=84..99)
        raw_df = raw_df.loc[~((raw_df["sensor_id"] == "S_NO_TEST") & (raw_df["timestamp"] >= t0 + pd.Timedelta(hours=60)))].copy()
        # S_MET_BAD loses wind_speed_mps during h=60..99 (causes zero test sequences under met_nan_policy="drop")
        bad_met = (raw_df["sensor_id"] == "S_MET_BAD") & (raw_df["timestamp"] >= t0 + pd.Timedelta(hours=60))
        raw_df.loc[bad_met, "wind_speed_mps"] = np.nan

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "partial_network.csv"
            raw_df.to_csv(csv_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                # 1. Default require_full_sensor_coverage=false emits warning and marks partial evaluation
                out_partial = tmp / "partial_out"
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    idx_partial = run_dl_experiment_matrix(
                        dataset_path=csv_path,
                        output_dir=out_partial,
                        availabilities=[0.9],
                        imputations=["mean"],
                        models=["cnn"],
                        save_checkpoints=False,
                    )
                self.assertEqual(mock_train.call_count, 1)
                self.assertTrue(any("PARTIAL_SENSOR_COVERAGE" in str(w.message) for w in caught))

                cov_top = idx_partial["sensor_coverage_summary"]
                self.assertEqual(cov_top["evaluation_coverage_status"], "partial_zero_test_sensors")
                self.assertTrue(cov_top["has_partial_sensor_coverage"])
                self.assertEqual(cov_top["sensors_missing_test_anywhere"], ["S_MET_BAD", "S_NO_TEST"])

                cell_dir = out_partial / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42"
                manifest = json.loads((cell_dir / "run_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["evaluation_coverage_status"], "partial_zero_test_sensors")
                per_s = manifest["per_sensor_diagnostics"]
                self.assertTrue(per_s["S_NO_TEST"]["zero_split_flags"]["zero_test"])
                self.assertTrue(per_s["S_NO_TEST"]["zero_split_flags"]["excluded_by_split_boundary"]["test"])
                self.assertEqual(per_s["S_NO_TEST"]["raw_rows_per_split_period"]["test"], 0)
                self.assertTrue(per_s["S_MET_BAD"]["zero_split_flags"]["zero_test"])
                self.assertFalse(per_s["S_MET_BAD"]["zero_split_flags"]["excluded_by_split_boundary"]["test"])
                self.assertGreater(per_s["S_MET_BAD"]["raw_rows_per_split_period"]["test"], 0)
                self.assertGreater(per_s["S_MET_BAD"]["loss_causes_marginal"]["lookback_meteorology_nan"], 0)

                # CLI output surfaces partial status cleanly
                stdout_buf = io.StringIO()
                with redirect_stdout(stdout_buf):
                    rc = cli_main([
                        "--dataset", str(csv_path),
                        "--output-dir", str(tmp / "cli_partial_out"),
                        "--availabilities", "0.9",
                        "--imputations", "mean",
                        "--models", "cnn",
                        "--no-checkpoints",
                    ])
                self.assertEqual(rc, 0)
                cli_out = stdout_buf.getvalue()
                self.assertIn("evaluation_coverage : partial_zero_test_sensors", cli_out)
                self.assertIn("S_MET_BAD", cli_out)

                # 2. Strict mode require_full_sensor_coverage=true rejects partial coverage BEFORE training
                calls_before = mock_train.call_count
                with self.assertRaises(ValueError):
                    run_dl_experiment_matrix(
                        dataset_path=csv_path,
                        output_dir=tmp / "strict_out",
                        config={"models": {"experiment": {"require_full_sensor_coverage": True}}},
                        availabilities=[0.9],
                        imputations=["mean"],
                        models=["cnn"],
                        save_checkpoints=False,
                    )
                self.assertEqual(mock_train.call_count, calls_before)

    def test_empty_global_test_split_rejected_before_training_and_resume_index_merge(self) -> None:
        raw_df = _make_panel(n_hours=60, sensors=("S1", "S2"))
        t0 = pd.Timestamp("2023-06-01T00:00:00Z")

        # Drop wind_speed_mps across ALL sensors during the test period (h=52..59)
        # so train > 0, val > 0, and global test == 0.
        test_outage = raw_df["timestamp"] >= t0 + pd.Timedelta(hours=52)
        empty_test_df = raw_df.copy()
        empty_test_df.loc[test_outage, "wind_speed_mps"] = np.nan

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_test_csv = tmp / "empty_test.csv"
            empty_test_df.to_csv(empty_test_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            with patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train:
                idx_fail = run_dl_experiment_matrix(
                    dataset_path=empty_test_csv,
                    output_dir=tmp / "empty_test_out",
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    save_checkpoints=False,
                    fail_fast=False,
                )
                # Empty global test split must be rejected BEFORE train_deep_learning_model()
                self.assertEqual(mock_train.call_count, 0)
                self.assertEqual(idx_fail["status_counts"], {"failed": 1})
                self.assertEqual(idx_fail["sensor_coverage_summary"]["evaluation_coverage_status"], "empty_test_split")

            # Resume & subset index merging recomputes top-level sensor_coverage_summary cleanly
            full_df = _make_panel(n_hours=80, sensors=("S1", "S2", "S3", "S4", "S5", "S6"))
            full_csv = tmp / "full.csv"
            full_df.to_csv(full_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
            merge_dir = tmp / "merge_out"
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=self._mock_train_result) as mock_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                # Step 1: Run CNN only on avail=0.9 (complete coverage)
                idx1 = run_dl_experiment_matrix(
                    dataset_path=full_csv,
                    output_dir=merge_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn"],
                    save_checkpoints=False,
                )
                self.assertEqual(idx1["sensor_coverage_summary"]["evaluation_coverage_status"], "complete")

                # Step 2: Resume CNN + add LSTM -> CNN skipped, sensor_coverage_summary recomputed cleanly
                idx2 = run_dl_experiment_matrix(
                    dataset_path=full_csv,
                    output_dir=merge_dir,
                    availabilities=[0.9],
                    imputations=["mean"],
                    models=["cnn", "lstm"],
                    save_checkpoints=False,
                    resume=True,
                )
                self.assertEqual(mock_train.call_count, 2)
                by_m = {c["model"]: c for c in idx2["cells"]}
                self.assertEqual(by_m["cnn"]["runner_action"], "resumed_skipped")
                self.assertEqual(by_m["lstm"]["runner_action"], "executed")
                self.assertIn("per_sensor_diagnostics", idx2["condition_consistency"][0])
                self.assertEqual(idx2["sensor_coverage_summary"]["evaluation_coverage_status"], "complete")

        # Invalid non-bool require_full_sensor_coverage raises ConfigError at load time
        with self.assertRaises(ConfigError):
            load_experiment_config(overrides={"models": {"experiment": {"require_full_sensor_coverage": "yes"}}})

    def test_cli_pm25_target_and_coverage_flags_isolation_resume_and_provenance(self) -> None:
        # 1. Parser tri-state defaults and mutually exclusive coverage flags
        parser = build_arg_parser()
        default_ns = parser.parse_args(["--smoke"])
        self.assertIsNone(default_ns.pm25_target)
        self.assertIsNone(default_ns.require_full_sensor_coverage)

        req_ns = parser.parse_args(["--smoke", "--require-full-sensor-coverage", "--pm25-target", "none"])
        self.assertTrue(req_ns.require_full_sensor_coverage)
        self.assertEqual(req_ns.pm25_target, "none")

        allow_ns = parser.parse_args(["--smoke", "--allow-partial-sensor-coverage", "--pm25-target", "log1p"])
        self.assertFalse(allow_ns.require_full_sensor_coverage)
        self.assertEqual(allow_ns.pm25_target, "log1p")

        with self.assertRaises(SystemExit) as ctx_bad_target:
            cli_main(["--smoke", "--pm25-target", "sqrt"])
        self.assertNotEqual(ctx_bad_target.exception.code, 0)

        with self.assertRaises(SystemExit) as ctx_mutex:
            cli_main(["--smoke", "--require-full-sensor-coverage", "--allow-partial-sensor-coverage"])
        self.assertNotEqual(ctx_mutex.exception.code, 0)

        def _transform_aware_mock_train(model_name, X, y, metadata, config=None, *, splits=None, run_seed=None, **kwargs):
            tr_mask = (splits == "train").to_numpy(dtype=bool)
            t_state = fit_target_transformer(y[tr_mask], config=config)
            if t_state["pm25_target"] == "log1p" and bool(t_state.get("apply_duan_smearing", True)):
                t_state = dict(t_state)
                t_state["smearing_factor"] = 1.05
            return {
                "model_name": model_name,
                "model": object(),
                "history": {"loss": [0.2], "val_loss": [0.25]},
                "scaler_state": {"method": "standard", "scope": "global", "mean": [0.0] * 8, "scale": [1.0] * 8},
                "target_state": t_state,
                "splits": splits,
                "run_seed": int(run_seed or 42),
                "checkpoint_path": None,
                "early_stopping_applied": True,
                "epochs_trained": 1,
                "batch_size": 16,
                "max_epochs": 1,
                "early_stopping_patience": 10,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 2. Separate output directories for log1p (YAML default) and none
            out_log1p = tmp / "out_log1p"
            out_none = tmp / "out_none"
            syn_df = _make_panel(n_hours=80, sensors=("PA_SYN_01", "PA_SYN_02", "PA_SYN_03", "PA_SYN_04", "PA_SYN_05", "PA_SYN_06"))
            syn_csv = tmp / "syn_panel.csv"
            syn_df.to_csv(syn_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                # Omitting --pm25-target inherits YAML default log1p
                rc_log = cli_main([
                    "--dataset", str(syn_csv),
                    "--synthetic",
                    "--output-dir", str(out_log1p),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                ])
                self.assertEqual(rc_log, 0)

                # Explicit --pm25-target none overrides target transform without clearing apply_duan_smearing
                rc_none = cli_main([
                    "--dataset", str(syn_csv),
                    "--synthetic",
                    "--output-dir", str(out_none),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--pm25-target", "none",
                    "--no-checkpoints",
                ])
                self.assertEqual(rc_none, 0)

            man_log = json.loads(
                (out_log1p / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            man_none = json.loads(
                (out_none / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            idx_log = json.loads((out_log1p / "experiment_index.json").read_text(encoding="utf-8"))
            idx_none = json.loads((out_none / "experiment_index.json").read_text(encoding="utf-8"))

            self.assertEqual(man_log["configuration"]["transform"]["pm25_target"], "log1p")
            self.assertEqual(man_log["target_state"]["pm25_target"], "log1p")
            self.assertIsNotNone(man_log["target_state"]["smearing_factor"])
            self.assertFalse(man_log["require_full_sensor_coverage"])
            self.assertFalse(idx_log["require_full_sensor_coverage"])

            self.assertEqual(man_none["configuration"]["transform"]["pm25_target"], "none")
            self.assertTrue(man_none["configuration"]["transform"]["apply_duan_smearing"])
            self.assertEqual(man_none["target_state"]["pm25_target"], "none")
            self.assertIsNone(man_none["target_state"]["smearing_factor"])

            # 3. Transform mismatch rejection on --resume in the same output_dir
            with self.assertRaises(SystemExit) as ctx_mismatch:
                cli_main([
                    "--dataset", str(syn_csv),
                    "--synthetic",
                    "--output-dir", str(out_log1p),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--pm25-target", "none",
                    "--no-checkpoints",
                    "--resume",
                ])
            self.assertNotEqual(ctx_mismatch.exception.code, 0)

            # 4. Backward compatibility: legacy manifest missing top-level require_full_sensor_coverage resumes cleanly
            man_log_path = out_log1p / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json"
            legacy_man = dict(man_log)
            legacy_man.pop("require_full_sensor_coverage", None)
            man_log_path.write_text(json.dumps(legacy_man, indent=2), encoding="utf-8")
            with patch(
                "src.models.runner.train_deep_learning_model",
                side_effect=AssertionError("Should resume cleanly without retraining"),
            ):
                rc_legacy = cli_main([
                    "--dataset", str(syn_csv),
                    "--synthetic",
                    "--output-dir", str(out_log1p),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                    "--resume",
                ])
            self.assertEqual(rc_legacy, 0)

            # 5. Partial sensor coverage CLI flags & YAML inheritance / override precedence
            partial_df = _make_panel(n_hours=80, sensors=("PA_SYN_01", "PA_SYN_02", "PA_SYN_03", "PA_SYN_04", "PA_SYN_05", "PA_SYN_06"))
            t0 = pd.Timestamp("2023-06-01T00:00:00Z")
            partial_df.loc[(partial_df["sensor_id"] == "PA_SYN_06") & (partial_df["timestamp"] >= t0 + pd.Timedelta(hours=56)), "wind_speed_mps"] = np.nan
            partial_csv = tmp / "partial_panel.csv"
            partial_df.to_csv(partial_csv, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

            # Omitting flag inherits YAML false -> warns and completes
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
                warnings.catch_warnings(record=True) as caught_default,
            ):
                warnings.simplefilter("always")
                rc_p_def = cli_main([
                    "--dataset", str(partial_csv),
                    "--synthetic",
                    "--output-dir", str(tmp / "partial_default"),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                ])
            self.assertEqual(rc_p_def, 0)
            self.assertTrue(any("PARTIAL_SENSOR_COVERAGE" in str(w.message) for w in caught_default))

            # Explicit --require-full-sensor-coverage overrides YAML false and rejects BEFORE training
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train) as mock_strict_train,
                self.assertRaises(SystemExit) as ctx_strict,
            ):
                cli_main([
                    "--dataset", str(partial_csv),
                    "--synthetic",
                    "--output-dir", str(tmp / "partial_strict_cli"),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                    "--require-full-sensor-coverage",
                ])
            self.assertEqual(ctx_strict.exception.code, 2)
            self.assertEqual(mock_strict_train.call_count, 0)

            # Simulate YAML having require_full_sensor_coverage=true:
            # omitted flag preserves YAML true (rejects before training), while
            # --allow-partial-sensor-coverage overrides YAML true cleanly.
            real_load_cfg = load_experiment_config

            def _yaml_strict_loader(*args, **kwargs):
                loaded = real_load_cfg(*args, **kwargs)
                loaded["models"]["experiment"]["require_full_sensor_coverage"] = True
                return loaded

            with (
                patch("src.models.runner.load_experiment_config", side_effect=_yaml_strict_loader),
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train) as mock_yaml_train,
                self.assertRaises(SystemExit) as ctx_yaml_strict,
            ):
                cli_main([
                    "--dataset", str(partial_csv),
                    "--synthetic",
                    "--output-dir", str(tmp / "partial_yaml_strict"),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                ])
            self.assertEqual(ctx_yaml_strict.exception.code, 2)
            self.assertEqual(mock_yaml_train.call_count, 0)

            out_allow = tmp / "partial_allow_override"
            with (
                patch("src.models.runner.load_experiment_config", side_effect=_yaml_strict_loader),
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train) as mock_allow_train,
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
                warnings.catch_warnings(record=True),
            ):
                warnings.simplefilter("always")
                rc_allow = cli_main([
                    "--dataset", str(partial_csv),
                    "--synthetic",
                    "--output-dir", str(out_allow),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                    "--allow-partial-sensor-coverage",
                ])
            self.assertEqual(rc_allow, 0)
            self.assertEqual(mock_allow_train.call_count, 1)

            allow_man = json.loads(
                (out_allow / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            allow_idx = json.loads((out_allow / "experiment_index.json").read_text(encoding="utf-8"))
            self.assertFalse(allow_man["require_full_sensor_coverage"])
            self.assertFalse(allow_idx["require_full_sensor_coverage"])

            # Complete dataset with --require-full-sensor-coverage records True in both manifests
            out_full_strict = tmp / "full_strict_true"
            with (
                patch("src.models.runner.train_deep_learning_model", side_effect=_transform_aware_mock_train),
                patch("src.models.runner.predict_original_units", side_effect=lambda m, X_sub, s, t, batch_size=256: np.ones(len(X_sub), dtype=np.float32)),
            ):
                rc_full = cli_main([
                    "--dataset", str(syn_csv),
                    "--synthetic",
                    "--output-dir", str(out_full_strict),
                    "--availabilities", "0.9",
                    "--imputations", "mean",
                    "--models", "cnn",
                    "--no-checkpoints",
                    "--require-full-sensor-coverage",
                ])
            self.assertEqual(rc_full, 0)
            strict_man = json.loads(
                (out_full_strict / "avail_0.9" / "mask_42" / "imp_mean" / "model_cnn" / "seed_42" / "run_manifest.json").read_text(encoding="utf-8")
            )
            strict_idx = json.loads((out_full_strict / "experiment_index.json").read_text(encoding="utf-8"))
            self.assertTrue(strict_man["require_full_sensor_coverage"])
            self.assertTrue(strict_idx["require_full_sensor_coverage"])


if __name__ == "__main__":
    unittest.main()
