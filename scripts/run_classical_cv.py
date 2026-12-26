"""Member 3: 5-fold time-ordered CV for the fixed settings of the batch run.

Each fold is saved as it finishes, so rerunning continues where it stopped.
Test rows are never used. The batch results are not changed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import src.classical as c
from run_classical_batch import AVAILABILITIES, IMPUTATIONS, SEED, _case_config
from src.common.config import load_config

FOLD_DIR = REPO_ROOT / "outputs" / "classical_experiments" / "cv_seed_42"
SUMMARY = REPO_ROOT / "docs" / "member_3_cv_results.csv"
DATASET = REPO_ROOT / "data" / "processed" / "edmonton_pm25_aqms_2023_2024_wide.csv"


def training_windows(raw_df, availability, method, config):
    shared, _ = c._resolve_leakage_safe_imputation_config(method, load_config())
    mask = c.generate_missing_mask(raw_df, availability=availability, seed=SEED, config=shared)
    imputed, _ = c.impute_pm25_with_diagnostics(
        c.apply_missing_mask(raw_df, mask), method=method, config=shared
    )
    X, y = c.build_ml_features(
        imputed, config, mask=mask, raw_df=raw_df, allow_missing_features=True
    )
    meta = X.index.to_frame(index=False)
    meta["sensor_id"] = meta["sensor_id"].astype("string")
    split = c.assign_chronological_split(
        meta, config, reference_timestamps=c.build_target_timestamp_spine(raw_df, config)
    )
    train = np.flatnonzero(
        (split == "train").to_numpy() & ~c._masked_target_flags(meta, mask)
    )
    return X, y, meta, train


def fold_rmse(model_name, X, y, fit_pos, val_pos, config, log_transform):
    # _final_fit takes XGBoost's early-stopping slice from inside the fit part,
    # so the validation fold is only used for scoring.
    model, smear, _ = c._final_fit(
        model_name,
        dict(config[model_name]["params"]),
        X.iloc[fit_pos],
        y.iloc[fit_pos],
        config,
        log_transform=log_transform,
    )
    prediction = c._inverse_log_prediction(
        c.predict_model(model, X.iloc[val_pos]), smear, log_transform=log_transform
    )
    error = y.iloc[val_pos].to_numpy(dtype=float) - prediction
    return float(np.sqrt(np.mean(error**2)))


def main() -> int:
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, _ = c.load_canonical_or_wide_dataset(DATASET)
    cases = [(a, m, True) for a in AVAILABILITIES for m in IMPUTATIONS]
    cases += [(a, "none", False) for a in AVAILABILITIES]
    started = time.perf_counter()
    rows = []
    for number, (availability, method, log_transform) in enumerate(cases, start=1):
        path = FOLD_DIR / f"{availability:g}_{method}_{'log' if log_transform else 'raw'}.csv"
        done = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if len(done) < 10:
            config = _case_config(log_transform)
            X, y, meta, train = training_windows(raw_df, availability, method, config)
            folds = c.make_time_ordered_folds(meta, train, n_splits=5)
            records = done.to_dict(orient="records")
            have = {(r["model"], r["fold"]) for r in records}
            for model_name in c.CLASSICAL_MODELS:
                for fold, (fit_pos, val_pos) in enumerate(folds, start=1):
                    if (model_name, fold) in have:
                        continue
                    score = fold_rmse(model_name, X, y, fit_pos, val_pos, config, log_transform)
                    records.append(
                        {
                            "model": model_name,
                            "availability": availability,
                            "method": method,
                            "log": "yes" if log_transform else "no",
                            "fold": fold,
                            "RMSE": score,
                        }
                    )
                    pd.DataFrame(records).to_csv(path, index=False)
                    print(
                        f"case {number}/{len(cases)} {model_name} fold {fold}/5 "
                        f"| {(time.perf_counter() - started) / 60:.1f} min",
                        flush=True,
                    )
            done = pd.DataFrame(records)
        rows.append(done)
    table = pd.concat(rows, ignore_index=True)
    summary = (
        table.groupby(["model", "availability", "method", "log"], sort=False)["RMSE"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "cv_RMSE_mean", "std": "cv_RMSE_std"})
    )
    summary.to_csv(SUMMARY, index=False)
    print(f"Finished. Summary saved to {SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
