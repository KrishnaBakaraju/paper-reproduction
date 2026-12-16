"""Unit tests for Stage 0 shared experimental protocol and infrastructure."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schema import CANONICAL_COLUMNS, load_processed_data
from src.common.seeds import set_global_seed
from src.data.canonicalize import wide_to_canonical
from src.evaluation.metrics import (
    align_and_filter_predictions,
    compute_metrics,
    evaluate_predictions,
    fit_duan_smearing_factor,
    forward_log_transform,
    inverse_log_duan,
)
from src.experiments.protocol import (
    build_ml_features,
    build_sequences,
    make_run_id,
    run_leakage_safe_imputation,
    save_predictions,
    split_chronological,
    upsert_metrics_row,
)
from src.missingness.masks import apply_missing_mask, generate_missing_mask


def _make_mini_canonical(n_hours: int = 60, n_sensors: int = 4) -> pd.DataFrame:
    ts = pd.date_range("2023-01-01T00:00:00Z", periods=n_hours, freq="1h", tz="UTC")
    coords = [
        ("27709", "1722", 53.629, -113.631, 655.9),
        ("52583", "1224", 53.489, -113.459, 677.6),
        ("24481", "1726", 53.528, -113.416, 664.8),
        ("24491", "1724", 53.535, -113.447, 666.9),
    ]
    rows: list[dict] = []
    for s_idx in range(n_sensors):
        sid, aid, lat, lon, alt = coords[s_idx]
        for h_idx, t in enumerate(ts):
            pm = 10.0 + s_idx * 2.5 + 0.2 * h_idx
            obs = True
            if s_idx == 0 and h_idx in (5, 45):
                pm = np.nan
                obs = False
            rows.append(
                {
                    "timestamp": t,
                    "sensor_id": sid,
                    "aqms_id": aid,
                    "pm25": pm,
                    "temperature_c": 5.0 + 0.1 * h_idx,
                    "relative_humidity_pct": 55.0,
                    "wind_speed_mps": 3.0,
                    "wind_direction_deg": 180.0,
                    "latitude": lat,
                    "longitude": lon,
                    "altitude_m": alt,
                    "pm25_observed": obs,
                }
            )
    df = pd.DataFrame(rows)
    df["sensor_id"] = df["sensor_id"].astype("string")
    df["aqms_id"] = df["aqms_id"].astype("string")
    df["pm25_observed"] = df["pm25_observed"].astype(bool)
    return df


class TestCanonicalProjection(unittest.TestCase):
    def test_wide_to_canonical_atm_cf1_and_ab_qc(self) -> None:
        base = _make_mini_canonical(n_hours=6, n_sensors=2)
        wide = base.drop(columns=["pm25", "pm25_observed"]).copy()
        wide["sensor_name"] = "test_sensor"
        wide["aqms_source_station_id"] = wide["aqms_id"]
        wide["pm25_atm_a"] = [10.0, 20.0, 100.0, np.nan, 12.0, np.nan] * 2
        wide["pm25_atm_b"] = [14.0, np.nan, 900.0, 16.0, 12.0, np.nan] * 2
        wide["pm25_cf_1_a"] = wide["pm25_atm_a"] * 1.2
        wide["pm25_cf_1_b"] = wide["pm25_atm_b"] * 1.2

        # Default atm_mean: average when both present, fallback to single channel, NaN when both NaN
        can_atm = wide_to_canonical(wide, {"protocol": {"pm25_channel_strategy": "atm_mean"}})
        self.assertEqual(tuple(can_atm.columns), CANONICAL_COLUMNS)
        s0 = can_atm[can_atm["sensor_id"] == "27709"].reset_index(drop=True)
        self.assertAlmostEqual(s0.loc[0, "pm25"], 12.0)
        self.assertAlmostEqual(s0.loc[1, "pm25"], 20.0)
        self.assertAlmostEqual(s0.loc[3, "pm25"], 16.0)
        self.assertTrue(pd.isna(s0.loc[5, "pm25"]))
        self.assertFalse(bool(s0.loc[5, "pm25_observed"]))

        # CF1 sensitivity option
        can_cf1 = wide_to_canonical(wide, {"protocol": {"pm25_channel_strategy": "cf1_mean"}})
        self.assertAlmostEqual(can_cf1[can_cf1["sensor_id"] == "27709"].iloc[0]["pm25"], 14.4)

        # Optional A/B QC filter removes extreme 100 vs 900 divergence
        can_qc = wide_to_canonical(
            wide, {"protocol": {"pm25_channel_strategy": "atm_mean", "ab_qc_max_diff": 200.0}}
        )
        s0_qc = can_qc[can_qc["sensor_id"] == "27709"].reset_index(drop=True)
        self.assertTrue(pd.isna(s0_qc.loc[2, "pm25"]))
        self.assertFalse(bool(s0_qc.loc[2, "pm25_observed"]))


class TestSharedProtocolAndLeakage(unittest.TestCase):
    def test_load_config_includes_protocol_models_and_experiments(self) -> None:
        cfg = load_config()
        self.assertIn("protocol", cfg)
        self.assertIn("models", cfg)
        self.assertIn("experiments", cfg)
        self.assertEqual(cfg["protocol"]["pm25_channel_strategy"], "atm_mean")
        self.assertEqual(cfg["protocol"]["forecast"]["lookback_hours"], 24)
        self.assertEqual(cfg["protocol"]["forecast"]["horizon_hours"], 1)

    def test_chronological_split_and_sequence_feature_alignment(self) -> None:
        cfg = load_config()
        df = _make_mini_canonical(n_hours=60, n_sensors=2)
        splits = split_chronological(df, cfg)

        for _, grp in df.assign(split=splits).groupby("sensor_id"):
            order = grp.sort_values("timestamp")["split"].tolist()
            # train -> validation -> test strictly monotonic
            rank = {"train": 0, "validation": 1, "test": 2}
            ranks = [rank[s] for s in order]
            self.assertEqual(ranks, sorted(ranks))

        X_seq, y_seq, meta_seq = build_sequences(
            df, lookback=24, horizon=1, config=cfg, split_series=splits
        )
        X_ml, y_ml, meta_ml = build_ml_features(
            df, config=cfg, split_series=splits, return_meta=True
        )
        self.assertEqual(X_seq.shape[1:], (24, 8))
        self.assertEqual(len(X_seq), len(X_ml))
        np.testing.assert_allclose(y_seq, y_ml.to_numpy())
        self.assertTrue((meta_seq["target_timestamp"] == meta_ml["target_timestamp"]).all())
        self.assertTrue((meta_seq["sensor_id"] == meta_ml["sensor_id"]).all())
        # Target timestamp is strictly 1 hour after window origin timestamp
        self.assertTrue(
            (meta_seq["target_timestamp"] - meta_seq["timestamp"] == pd.Timedelta(hours=1)).all()
        )
        # No sequence crosses split boundary (origin and target in same split)
        split_lookup = df.assign(split=splits).set_index(["sensor_id", "timestamp"])["split"]
        origin_splits = [
            split_lookup.loc[(r.sensor_id, r.timestamp)] for r in meta_seq.itertuples()
        ]
        self.assertEqual(origin_splits, meta_seq["split"].tolist())

    def test_contiguity_guard_drops_gapped_windows(self) -> None:
        cfg = load_config()
        df = _make_mini_canonical(n_hours=75, n_sensors=1)
        # Remove hour 20 to create a 2h jump inside the sensor timeline
        df = df[df["timestamp"] != pd.Timestamp("2023-01-01T20:00:00Z")].reset_index(drop=True)
        X_seq, _, meta = build_sequences(df, lookback=24, horizon=1, config=cfg)
        # No window may span across hour 19 -> hour 21
        spans = meta["target_timestamp"] - meta["timestamp"]
        self.assertTrue((spans == pd.Timedelta(hours=1)).all())
        self.assertGreater(len(X_seq), 0)

    def test_leakage_safe_kriging_isolates_train_from_test_mutations(self) -> None:
        cfg = load_config()
        df = _make_mini_canonical(n_hours=40, n_sensors=4)
        splits = split_chronological(df, cfg)
        mask = generate_missing_mask(df, availability=0.6, seed=42, config=cfg)
        masked_a = apply_missing_mask(df, mask)

        # Mutate test-split PM2.5 dramatically in masked_b
        masked_b = masked_a.copy(deep=True)
        test_obs = (splits == "test") & masked_b["pm25"].notna()
        masked_b.loc[test_obs, "pm25"] = masked_b.loc[test_obs, "pm25"] * 50.0 + 500.0

        imp_a = run_leakage_safe_imputation(masked_a, "kriging", cfg, split_series=splits)
        imp_b = run_leakage_safe_imputation(masked_b, "kriging", cfg, split_series=splits)

        train_mask = splits == "train"
        np.testing.assert_allclose(
            imp_a.loc[train_mask, "pm25"].to_numpy(),
            imp_b.loc[train_mask, "pm25"].to_numpy(),
            equal_nan=True,
        )

    def test_ground_truth_eligibility_and_duan_smearing(self) -> None:
        raw_df = _make_mini_canonical(n_hours=10, n_sensors=2)
        # Include an originally missing row (s0, h=5) with a fake imputed y_true
        preds = pd.DataFrame(
            {
                "timestamp": raw_df["timestamp"].iloc[:6],
                "target_timestamp": raw_df["timestamp"].iloc[:6],
                "sensor_id": raw_df["sensor_id"].iloc[:6],
                "y_true": [10.0, 10.2, 10.4, 10.6, 10.8, 999.0],
                "y_pred": [10.0, 10.2, 10.4, 10.6, 10.8, 50.0],
                "model": "rf",
                "imputation": "mean",
                "availability": 0.9,
                "run_seed": 42,
                "split": "test",
                "scale": "original",
            }
        )
        # Shuffle predictions to verify alignment by (sensor_id, target_timestamp)
        preds_shuffled = preds.sample(frac=1.0, random_state=7).reset_index(drop=True)
        eligible = align_and_filter_predictions(preds_shuffled, raw_df)
        self.assertEqual(len(eligible), 5)  # h=5 (pm25_observed=False) excluded

        metrics_df = evaluate_predictions(preds_shuffled, {}, raw_df=raw_df)
        self.assertEqual(int(metrics_df.loc[0, "n_samples"]), 5)
        self.assertAlmostEqual(float(metrics_df.loc[0, "MAE"]), 0.0)
        self.assertAlmostEqual(float(metrics_df.loc[0, "RMSE"]), 0.0)

        # Log + Duan smearing round-trip
        y_orig = np.array([5.0, 12.0, 25.0, 40.0])
        z = forward_log_transform(y_orig, offset=1.0)
        smear = fit_duan_smearing_factor(z, z)
        self.assertAlmostEqual(smear, 1.0)
        recovered = inverse_log_duan(z, smearing_factor=smear, offset=1.0)
        np.testing.assert_allclose(recovered, y_orig)
        self.assertEqual(compute_metrics(y_orig, y_orig)["R2"], 1.0)

    def test_seed_and_result_storage_helpers(self) -> None:
        set_global_seed(42)
        run_id = make_run_id(model="rf", imputation="kriging", availability=0.9, seed=42)
        self.assertEqual(run_id, "rf__kriging__avail90__scale-original__seed42")

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "preds.csv"
            metrics_path = Path(tmp) / "metrics.csv"
            df = pd.DataFrame(
                {
                    "timestamp": ["2023-01-01T00:00:00Z"],
                    "target_timestamp": ["2023-01-01T01:00:00Z"],
                    "sensor_id": ["27709"],
                    "y_true": [12.0],
                    "y_pred": [11.5],
                    "model": ["rf"],
                    "imputation": ["none"],
                    "availability": [0.9],
                    "run_seed": [42],
                    "split": ["test"],
                    "scale": ["original"],
                }
            )
            save_predictions(df, pred_path)
            self.assertTrue(pred_path.exists())

            upsert_metrics_row({"run_id": run_id, "MAE": 0.5}, metrics_path)
            upsert_metrics_row({"run_id": run_id, "MAE": 0.4}, metrics_path)
            saved_m = pd.read_csv(metrics_path)
            self.assertEqual(len(saved_m), 1)
            self.assertAlmostEqual(float(saved_m.loc[0, "MAE"]), 0.4)

    def test_synthetic_dataset_loads_through_shared_protocol(self) -> None:
        cfg = load_config()
        syn = load_processed_data("data/synthetic/synthetic_pm25_90d.csv", timezone=cfg["data"]["timezone"], stage="raw")
        splits = split_chronological(syn, cfg)
        self.assertEqual(set(splits.unique()), {"train", "validation", "test"})
