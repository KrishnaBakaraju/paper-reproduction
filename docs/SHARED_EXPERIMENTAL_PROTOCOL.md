# Shared Experimental Protocol (Stage 0 Freeze)

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna`  
**Config Authority:** [`configs/models.yaml`](../configs/models.yaml), [`configs/experiments.yaml`](../configs/experiments.yaml), [`configs/missingness.yaml`](../configs/missingness.yaml), [`configs/data.yaml`](../configs/data.yaml), [`configs/base.yaml`](../configs/base.yaml)

---

## 1. Finalized Protocol Decisions (Engineering Defaults)

All parameters below are centralized in YAML and enforced by shared modules—never hardcode them inside model scripts:

1. **Canonical PM₂.₅ Projection (`src/data/canonicalize.py`):**
   - **Primary provisional target:** `pm25_channel_strategy: "atm_mean"` — `(pm25_atm_a + pm25_atm_b) / 2` (with single-channel fallback if one channel is `NaN`), preserving `pm25_observed = pm25.notna()`.
   - **Sensitivity option:** `pm25_channel_strategy: "cf1_mean"` (`pm25_cf_1_a`/`b`), plus optional A/B spike QC (`ab_qc_max_diff`, `ab_qc_max_pm25`, disabled by default for raw faithfulness).
   - Original 26-column wide dataset (`data/processed/edmonton_pm25_aqms_2023_2024_wide.csv`) remains untouched.
2. **Ordered Feature Set & Forecast Horizon (`configs/models.yaml`):**
   - `feature_columns`: `["pm25", "temperature_c", "relative_humidity_pct", "wind_speed_mps", "wind_direction_deg", "latitude", "longitude", "altitude_m"]`
   - `lookback_hours: 24`, `horizon_hours: 1` (per-sensor windows `[t-23, ..., t]` predicting `pm25(sensor_id, t + 1)`).
3. **Chronological Splitting (`split_chronological` in `src/experiments/protocol.py`):**
   - Per sensor sorted by `timestamp` (`UTC`, provisional): first `80%` train+val (`68%` `train`, `12%` `validation`), final `20%` `test`.
   - `build_sequences` and `build_ml_features` enforce strict 1-hour contiguity and **never** allow windows to cross sensor boundaries or split boundaries.
4. **Leakage-Safe Imputation (`run_leakage_safe_imputation` in `src/experiments/protocol.py`):**
   - Under `kriging` with `variogram_fitting: "pooled_empirical_ols"`, `train`, `validation`, and `test` splits are imputed separately so test-period semivariances never leak into training/validation variogram fits.
5. **Covariate `NaN` Policy & Data Retention:**
   - Current default `covariate_na_policy: "drop_incomplete_windows"` drops `52583` and `53221` (`AQMS 1224` missing wind in test split, leaving `0` test targets). Stage 2 audit ([`docs/STAGE_2_INTEGRATION_REPORT.md`](STAGE_2_INTEGRATION_REPORT.md)) recommends leakage-safe meteorological imputation (Strategy C, retaining `97.98%` of test targets across all 8 sensors) as the primary real-data policy, keeping `drop_incomplete_windows` as a documented sensitivity check.
6. **Ground-Truth Eligibility & Evaluation (`src/evaluation/metrics.py`):**
   - `align_and_filter_predictions` joins predictions to the unmasked canonical raw DataFrame on `(sensor_id, target_timestamp)` and evaluates **only** rows where `pm25_observed == True`.
   - Metrics (`MAE`, `RMSE`, `R2`, `n_samples`) are always computed on the original PM₂.₅ scale (µg/m³).
   - For Table 8 log-transform comparison (`log(y + 1.0)`), `fit_duan_smearing_factor` fits strictly on training residuals and `inverse_log_duan` restores the original scale.
7. **Deterministic Seeding & Run Storage:**
   - `set_global_seed(seed)` in [`src/common/seeds.py`](../src/common/seeds.py) seeds Python, NumPy, and PyTorch (`seed=42` default; `[42, 43, 44, 45, 46]` for Table 12).
   - Run IDs use `make_run_id(...)`, predictions save via `save_predictions(...)` to `outputs/predictions/{run_id}.csv`, and metrics upsert via `upsert_metrics_row(...)` to `outputs/metrics/experiment_metrics.csv`.

---

## 2. Remaining Unresolved Research Ambiguities

These items are **not** confirmed by Chowdhury et al. (2026) and remain explicit configurable assumptions:
- PurpleAir PM₂.₅ correction variant (`atm` vs. `cf_1`) and A/B spike QC threshold (`24491`, `53143`, `53221`, `24513`).
- Timezone convention (`UTC` provisional vs. local `MST`).
- Availability vs. missingness terminology (`90%`, `60%`, `30%` data availability), random vs. block gap pattern, and `none` deletion scope.
- Chronological vs. random 80/20 split, per-sensor `(24, 8)` vs. multi-station tensor layout, and `log(y + 1.0)` Duan smearing details.
- LSTM-AM attention/reshape placement (`variant: "table7"` default vs. `"post_bilstm32"`).
- Statistical post-hoc test (Table 12 Nemenyi vs. prose Wilcoxon) and meaning of "additional five runs".
- DL framework choice (`dl_framework: "pytorch"` locally for RTX 3050 CUDA vs. paper's TensorFlow `2.14` / Keras).

---

## 3. Shared Interfaces for Members 3 and 4

```python
from src.common.config import load_config
from src.common.seeds import set_global_seed
from src.common.logging import get_logger, save_run_log
from src.data.canonicalize import load_canonical_research_dataset, wide_to_canonical
from src.missingness.masks import generate_missing_mask, apply_missing_mask
from src.experiments.protocol import (
    split_chronological,
    run_leakage_safe_imputation,
    build_ml_features,
    build_sequences,
    make_run_id,
    save_predictions,
    upsert_metrics_row,
)
from src.evaluation.metrics import (
    evaluate_predictions,
    forward_log_transform,
    fit_duan_smearing_factor,
    inverse_log_duan,
)
```

Both Member 3 (`src/models/classical.py`) and Member 4 (`src/models/{cnn,lstm,lstm_attention}.py`) must consume DataFrames prepared via `split_chronological` → `generate_missing_mask` / `apply_missing_mask` → `run_leakage_safe_imputation` → `build_ml_features` / `build_sequences`, and evaluate via `evaluate_predictions(..., raw_df=raw_df)`.
