# Member 2 Handover — Missingness Simulation and Spatial Imputation

**Workstream:** Member 2 (Missingness Simulation and Imputation)  
**Branch:** `krishna`  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)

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
| Spatial Kriging | Empirical variogram + spatial covariance weights | Variogram family, fitting scope, coordinate projection, temporal handling | Ordinary Kriging (`scipy.linalg.solve` + `scipy.optimize.least_squares`), `variogram_model="spherical"`, `variogram_fitting="pooled_empirical_ols"`, `projection="local_tangent_km"`, `temporal_handling="per_timestamp"`, `min_observations=3`, `clip_non_negative=true` |

---

## 4. Output Schemas

- **Mask DataFrame (`generate_missing_mask`):** Exact index alignment with input `df`, containing `timestamp`, `sensor_id`, `artificially_masked` (`bool`), `availability_target` (`float64`), and `seed` (`int64`). Never modifies `pm25_observed`.
- **Diagnostics JSON (`outputs/metrics/missingness_synthetic_diagnostics.json`):** Per `(availability, method)` condition records `original_availability`, `requested_availability`, `achieved_overall_availability`, `achieved_observed_availability`, `originally_missing_count`, `artificially_masked_count`, `imputed_count`, `remaining_missing_count`, `dropped_missing_count`, `estimator_observations_summary`, `estimator_meta`, `per_sensor_mask`, and `per_sensor_imputation`.

---

## 5. Execution and Validation Commands

```powershell
python -m src.missingness.imputation
python -m unittest discover -s tests -v
```

---

## 6. Leakage Audit, Known Limitations, and Integration Instructions for Members 3 & 4

1. **Leakage considerations:**
   - Under default `mean` (`grouping_key="timestamp"`), `knn`, and `kriging` (`temporal_handling="per_timestamp"`), PM₂.₅ estimates at timestamp $t$ use **only** spatial neighbors at timestamp $t$ (no future PM₂.₅ observations).
   - **Important exception:** `kriging.variogram_fitting="pooled_empirical_ols"` fits one global variogram across all timestamps in `df`. If `df` contains combined train+test splits, global variogram parameters reflect test-period semivariances unless fit on training-split data only or switched to `variogram_fitting="per_timestamp_ols"`. Likewise, `mean.grouping_key="hour_of_day"` would pool across future days if enabled.
2. **Evaluation population differences:** `none` (`drop_missing_pm25_rows`) removes missing rows, and `mean`/`knn`/`kriging` can leave different residual `NaN` counts at 30% availability. Members 3 and 4 **must** align predictions by `(sensor_id, target_timestamp)` and evaluate **only** against genuine observed `pm25` (`pm25_observed == True` from the raw dataset), never against imputed values on originally missing (`pm25_observed == False`) rows.
3. **Residual `NaN`s after imputation:** Validate imputed inputs with `validate_processed_data(df, stage="imputed")`.
4. **Shared masks:** Pass the exact same `mask = generate_missing_mask(raw_df, availability, seed, cfg)` to all model families for a given experiment condition.
5. **Synthetic disclaimer:** `outputs/metrics/missingness_synthetic_diagnostics.json` was generated on `data/synthetic/synthetic_pm25_90d.csv` strictly for software integration and must never be reported as research results.
