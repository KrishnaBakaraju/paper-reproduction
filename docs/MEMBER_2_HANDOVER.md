# Member 2 Handover — Missingness Simulation and Spatial Imputation

**Workstream:** Member 2 (Missingness Simulation and Imputation)  
**Branch:** `tejaswini`  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)

**Status:** Implementation and synthetic validation complete (67 tests passing). The real-data run is pending Member 1's wide CSV and the single `pm25` selection rule (see Section 9).

---

## 1. Implemented Modules and Shared Interfaces

All shared contract signatures in Section 8 of the contract are implemented without breaking changes:

- [`src/missingness/masks.py`](../src/missingness/masks.py):
  - `generate_missing_mask(df: pd.DataFrame, availability: float, seed: int, config: dict) -> pd.DataFrame`
  - `apply_missing_mask(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame`
  - `validate_mask_alignment(df: pd.DataFrame, mask: pd.DataFrame) -> None`
  - `summarize_mask(df: pd.DataFrame, mask: pd.DataFrame) -> dict[str, Any]`
- [`src/missingness/mean.py`](../src/missingness/mean.py): `impute_mean(df, config)`
- [`src/missingness/knn.py`](../src/missingness/knn.py): `haversine_distance_km(...)`, `impute_knn(df, config)`
- [`src/missingness/kriging.py`](../src/missingness/kriging.py): `project_coordinates(...)`, `evaluate_variogram(...)`, `fit_empirical_variogram(...)`, `impute_kriging(df, config)`
- [`src/missingness/imputation.py`](../src/missingness/imputation.py):
  - `impute_pm25(df: pd.DataFrame, method: str, config: dict) -> pd.DataFrame`
  - `impute_pm25_with_diagnostics(...)`
  - `apply_no_imputation_baseline(...)`
  - `compute_imputation_diagnostics(...)`
  - `run_synthetic_integration(...)`

---

## 2. Configuration Parameters (`configs/missingness.yaml`)

All Member 2 settings live centrally in [`configs/missingness.yaml`](../configs/missingness.yaml) and are automatically merged by `load_config()` in [`src/common/config.py`](../src/common/config.py).

- `missingness.availability_levels`: `[0.9, 0.6, 0.3]` (90%, 60%, 30% **data availability**, not missingness)
- `missingness.imputation_methods`: `["none", "mean", "knn", "kriging"]`
- `missingness.seed`: `42`
- `missingness.masking`: `availability_target_mode`, `pattern`, `stratify_by_sensor`, `block_min_hours`, `block_max_hours`
- `missingness.imputation.none`: `deletion_policy`
- `missingness.imputation.mean`: `grouping_key`, `min_sensor_fraction`
- `missingness.imputation.knn`: `k`, `weighting`, `power`, `distance_epsilon_km`, `zero_distance_policy`, `min_neighbors`, `tie_handling`
- `missingness.imputation.kriging`: `variogram_model`, `variogram_fitting`, `projection`, `temporal_handling`, `neighborhood`, `max_neighbors`, `min_observations`, `variogram_n_lags`, `regularization`, `clip_non_negative`

---

## 3. Paper Specification vs. Ambiguities vs. Implementation Assumptions

| Component | Explicitly Specified by Paper | Left Ambiguous by Paper | Implemented Configurable Assumption |
|---|---|---|---|
| Availability levels | Results tables label `90%`, `60%`, `30%` data available | Methods prose says `30%, 60%, 90% missing data` | Interpret `[0.9, 0.6, 0.3]` as target availability (`observed_subset` default; `overall_dataset` supported) |
| Masking pattern | Reducing available observations across sensors | Random vs. block gap structure & per-sensor stratification | `pattern="random"`, `stratify_by_sensor=true` (`"block"` also supported), `np.random.default_rng(seed)` |
| No-imputation (`none`) | Removing missing values to form complete dataset | Row-wise PM₂.₅ vs. complete-feature deletion | `deletion_policy="drop_missing_pm25_rows"` (never drops whole sensors/timestamps; `"drop_any_feature_na_rows"` and `"keep_na"` supported) |
| Mean imputation | Mean across available sensors; `>= 50%` sensors must be known | Timestamp-matched vs. hour-of-day grouping | `grouping_key="timestamp"`, `min_sensor_fraction=0.5` (`"hour_of_day"` and `"sensor_hour_of_day"` supported) |
| Geographic KNN | Haversine distance + distance-weighted neighbor average | Exact `k`, weighting power, zero-distance & tie handling | `k=3`, `weighting="inverse_distance"` (`power=1.0`), `zero_distance_policy="exact_mean"`, `min_neighbors=1`, `tie_handling="deterministic_sensor_id"` |
| Spatial Kriging | Empirical variogram + spatial covariance weights | Variogram family, fitting scope, coordinate projection, temporal handling | Ordinary Kriging (`scipy.linalg.solve` + `scipy.optimize.least_squares`), `variogram_model="spherical"`, **`variogram_fitting="per_timestamp_ols"`** (changed from `pooled_empirical_ols` to avoid leakage), `projection="local_tangent_km"`, `temporal_handling="per_timestamp"`, `min_observations=3`, `clip_non_negative=true` |

---

## 4. Output Schemas

- **Mask DataFrame (`generate_missing_mask`):** Exact index alignment with input `df`, containing `timestamp`, `sensor_id`, `artificially_masked` (`bool`), `availability_target` (`float64`), and `seed` (`int64`). Never modifies `pm25_observed`.
- **Diagnostics JSON (`outputs/metrics/missingness_synthetic_diagnostics.json`):** Per `(availability, method)` condition records `original_availability`, `requested_availability`, `achieved_overall_availability`, `achieved_observed_availability`, `originally_missing_count`, `artificially_masked_count`, `imputed_count`, `remaining_missing_count`, `dropped_missing_count`, `estimator_observations_summary`, `estimator_meta`, `per_sensor_mask`, and `per_sensor_imputation`. This file is regenerated on each run and is not committed.

---

## 5. Execution and Validation Commands

```powershell
python -m src.missingness.imputation
python -m pytest
python -m unittest discover -s tests -v
```

`pytest` is pinned to `8.3.5` in `requirements.txt`. Version 9.2.0 crashes on Python 3.10 with an `INTERNALERROR`. The full suite takes about 2.5 minutes because per-timestamp kriging fits a variogram at every timestamp.

---

## 6. Leakage Audit and Known Limitations

1. **Per-timestamp methods:** under default `mean` (`grouping_key="timestamp"`), `knn`, and `kriging` (`temporal_handling="per_timestamp"`), PM₂.₅ estimates at timestamp $t$ use **only** spatial neighbors at timestamp $t$. No future observations are used.
2. **Kriging variogram (fixed):** the default is now `variogram_fitting="per_timestamp_ols"`. Each estimate fits its variogram using only that timestamp's observed sensors.
   - A timestamp with fewer than 3 observed sensors is skipped and stays `NaN`. In per-timestamp mode the code never falls back to the pooled variogram.
   - `pooled_variogram_params` in the diagnostics JSON is still computed but is **reporting only** in this mode. It does not feed any estimate.
   - Two tests cover this. `test_kriging_variogram_duplicate_coords_singular_and_no_future_leak` checks that changing a later timestamp does not change an earlier estimate. `test_kriging_per_timestamp_never_uses_pooled_fallback` forces `min_observations=2` and checks the same thing. The second test fails on the previous code.
3. **Pooled mode still leaks:** `variogram_fitting="pooled_empirical_ols"` fits one global variogram across all timestamps in `df`. If `df` combines train and test periods, the parameters reflect test-period semivariances. Do not use it with combined splits. Likewise, `mean.grouping_key="hour_of_day"` pools across future days if enabled.
4. **Runtime:** per-timestamp kriging is slow. Time the real run (17,544 timestamps × 3 availability levels) before committing to a schedule.

---

## 7. Identifying Imputed Values, Ground Truth and Residual NaN

**`pm25_observed` is never modified** by masking or imputation. It always means "this cell was observed in the raw data." Imputation never changes a surviving observed value (`test_imputation_never_changes_observed_values` checks this across all 4 methods and 3 availability levels).

**How to identify an imputed cell:** compare the masked input with the imputed output, matched on `(sensor_id, timestamp)`. A cell is imputed when `pm25` is `NaN` in the masked input and non-`NaN` in the output. This includes artificially masked cells and originally missing cells. Do not rely on `pm25_observed` to find imputed cells.

**Ground-truth rule:** score predictions only against the raw `pm25` where raw `pm25_observed == True`. Originally missing cells are also filled by imputation, which is why `imputed_count` exceeds `artificially_masked_count` in the diagnostics. These filled values are estimates and must never be used as ground truth.

**Residual `NaN` policy:**
- A cell that cannot be imputed stays `NaN`. The causes are too few observed sensors (`mean`: below 50%), too few neighbors (`knn`), or fewer than 3 observations (`kriging`).
- It is never filled with `0`, a global mean, or a value from another timestamp.
- Validate imputed inputs with `validate_processed_data(df, stage="imputed")`, which allows residual `NaN`.
- `none` (`drop_missing_pm25_rows`) removes rows instead of leaving `NaN`, so it has 0 remaining `NaN` and a smaller row count.
- *To confirm with Members 3 and 4:* drop residual-`NaN` rows from training and evaluation, and report how many were excluded per condition.

**Synthetic diagnostics (software-integration only, never research results):**

| Availability | Method | Masked | Imputed | Remaining NaN |
|---|---|---:|---:|---:|
| 0.9 | none | 1,638 | 0 | 0 |
| 0.9 | mean | 1,638 | 2,513 | 15 |
| 0.9 | knn | 1,638 | 2,528 | 0 |
| 0.9 | kriging | 1,638 | 2,528 | 0 |
| 0.6 | none | 6,557 | 0 | 0 |
| 0.6 | mean | 6,557 | 4,819 | 2,628 |
| 0.6 | knn | 6,557 | 7,431 | 16 |
| 0.6 | kriging | 6,557 | 6,524 | 923 |
| 0.3 | none | 11,473 | 0 | 0 |
| 0.3 | mean | 11,473 | 1,318 | 11,045 |
| 0.3 | knn | 11,473 | 11,067 | 1,296 |
| 0.3 | kriging | 11,473 | 3,973 | 8,390 |

"Remaining NaN" includes originally missing cells that could not be filled, not only masked cells.

---

## 8. Integration Instructions for Members 3 and 4

1. **Shared masks:** pass the exact same `mask = generate_missing_mask(raw_df, availability, seed, cfg)` to all model families for a given experiment condition. Ready-made files from the synthetic data are produced by `scripts/save_missingness_outputs.py` (see Section 10).
2. **Alignment:** align predictions by `(sensor_id, target_timestamp)`. Row positions are not stable because `none` deletes rows.
3. **Evaluation population:** methods leave different residual `NaN` counts, especially at 30% availability. *To confirm with the team:* compare methods on the same set of scored cells, or report coverage (share of target cells with a prediction) next to each error metric.
4. **Ground truth:** follow Section 7. Evaluate only against raw observed `pm25`.
5. **Synthetic disclaimer:** `outputs/metrics/missingness_synthetic_diagnostics.json` was generated on `data/synthetic/synthetic_pm25_90d.csv` strictly for software integration and must never be reported as research results.

---

## 9. Real-Data Run: Pending and Caveats

**Not yet done:** the run on `data/processed/edmonton_pm25_aqms_2023_2024_wide.csv`. It waits on the single `pm25` selection rule, which is not yet signed off. Member 1's recommended default is `(pm25_atm_a + pm25_atm_b) / 2`, with a sensitivity check against A/B QC filtering and `pm2.5_cf_1`. The wide CSV has 26 columns, so it must be reduced to the 12-column canonical schema first.

**Caveats for the real data** (from Member 1's handover):
- **Outages:** PurpleAir coverage is 96.63% overall, and sensor `53221` is lowest at 90.29%. Real gaps will add to the artificial mask and lower effective availability.
- **Channel spikes:** sensors `24491`, `53143`, `53221` and `24513` have A/B channel saturation spikes. Unfiltered values can reach about 3,335 µg/m³ on `24491` and would distort mean and kriging estimates. Apply the agreed A/B QC before imputing.
- **Wind missingness:** station `1224` (sensors `52583`, `53221`) is 37.813% missing for wind speed and direction. Do not assume complete meteorology.
- **Timezone:** `UTC` is provisional (`timezone_is_provisional: true`).
- **Residual `NaN`:** expect more than on the synthetic data at 30% availability, because the real data starts with gaps and only 8 sensors.
- **Runtime:** see Section 6, item 4.

---

## 10. Pending Items

1. Real-data run (waiting on Member 1's `pm25` selection rule).
2. Confirm with Members 3 and 4 the two team decisions marked "to confirm" in Sections 7 and 8.

**Done:** saved masks and imputed files are generated by `python scripts\save_missingness_outputs.py` (on PowerShell, run `$env:PYTHONPATH="."` first) into `outputs/masks/` and `outputs/imputed/`. They are not committed; regenerate them with the shared seed and config. Names: `mask_avail{30|60|90}_seed42.csv` and `imputed_avail{30|60|90}_{none|mean|knn|kriging}_seed42.csv`. Pass `--input <12-column CSV>` for real data.