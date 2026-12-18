# Academic Presentation Outline — DWDM PM₂.₅ Reproduction

**Title:** *PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data* (Chowdhury et al., *Scientific Reports*, 2026)  
**Target Audience:** Academic Project Evaluation / DWDM Review Panel

---

## Slide 1 — Title & Research Problem
- **Problem:** Low-cost PurpleAir PA-II sensors suffer intermittent outages; missingness degrades `24h -> 1h` PM₂.₅ forecasting.
- **Objective:** Faithfully reproduce and critically audit Chowdhury et al. (2026) across 4 imputers × 3 availability levels × 5 models.

## Slide 2 — Original Paper Methodology & Unresolved Ambiguities
- **Study Design:** 8 Edmonton PurpleAir sensors + 4 AQMS stations (2023–2024), 90%/60%/30% availability, `none`/`mean`/`knn`/`kriging`, RF/XGBoost/CNN/BiLSTM/LSTM-AM.
- **Documented Ambiguities:** `atm` vs. `cf_1`, `UTC` vs. `MST`, availability vs. missingness wording, chronological vs. random split, LSTM-AM attention placement, Wilcoxon vs. Nemenyi.

## Slide 3 — DWDM & Shared Reproduction Architecture
- **Diagram:** Include Mermaid pipeline diagram from `docs/MEMBER_3_4_IMPLEMENTATION_PLAN.md` Section 6 (`Wide CSV -> Canonical 12-Col -> Chronological Split -> Shared Mask -> Leakage-Safe Imputer -> Models -> Aligned Evaluator`).
- **Four-Member Modularity:** Member 1 (Acquisition/ETL), Member 2 (Masks/Imputation), Member 3 (RF/XGBoost), Member 4 (CNN/BiLSTM/LSTM-AM).

## Slide 4 — Dataset, AQMS Handoffs & Preprocessing
- **Volume:** `140,352` sensor-hour rows (`8 × 17,544` UTC hours); `96.63%` PurpleAir coverage; 3 AQMS station ID handoffs on `2024-03-01` (`0` gaps/overlaps).
- **Data Retention Audit (Table):** Strategy A (`drop_incomplete_windows`: `70.93%` test targets, drops `52583`/`53221` due to `1224` missing wind) vs. **Strategy C** (circular wind mean + train-only fallback: `97.98%` test targets, all 8 sensors retained).

## Slide 5 — Missingness Simulation & Spatial Imputation
- **Masks:** Stratified random masks (`seed=42`) at `90%`, `60%`, `30%` availability (`pm25_observed` immutable).
- **Imputers:** `none` (row drop), `mean` (`>=50%` sensors), `knn` (`k=3` Haversine), `kriging` (Ordinary Kriging, spherical variogram, split-isolated `pooled_empirical_ols`).

## Slide 6 — Five Forecasting Models
- **Classical ML (Member 3):** RF & XGBoost on `31` tabular features (`24h` PM₂.₅ lags + meteo + geo); `staged_exploratory` mode due to `466s`/fit RF and `61,440`-combo XGBoost cost.
- **Deep Learning (Member 4, PyTorch CUDA RTX 3050):** `PM25CNN`, `PM25BiLSTM` (`64->32`, `L2=0.01`), `PM25LSTMAM` (`variant="table7"`).

## Slide 7 — Experimental Design & Execution Status
- **Matrix:** `60/60` primary cells executed (`40` valid, `20` empty `n=0` at `60%`/`30%` where 25 contiguous hours do not occur).
- **Sensitivity Arms:** `table8_log` (`5/5`), `atm_qc` (`5/5`), Strategy A `meteo_none` (`5/5`); `84/84` unit/integration tests passing.

## Slide 8 — Primary vs. Fair Common-Target Results
- **Charts:** `outputs/figures/rmse_comparison.png` alongside `outputs/figures/common_target_rmse_all4.png` (`n=2,103`) and `outputs/figures/common_target_rmse_imputed3.png` (`n=25,276`).
- **Key Finding:** Condition-specific `lstm + none` (`7.7353`, `n=2,103`) vs. `rf + kriging` (`43.1956`, `n=26,090`) is driven by selection bias; on common `2,103` targets, `rf + kriging` is `9.0022` and `lstm + kriging` is `8.1776`.

## Slide 9 — PM₂.₅ Channel QC Sensitivity (Sensor `24491`)
- **Chart & Table:** `outputs/figures/qc_sensitivity.png` + 3-population table (`raw_pop`, `raw_on_qc`, `common_targets`).
- **Key Finding:** Filtering `0.24%` of Channel B saturation faults (`|A-B|<=50`, `<=500`) drops common-target RMSE from `39.2–48.5` to `4.22–5.62 µg/m³` (`R² = 0.847–0.913`), approaching the paper's `4.5208 µg/m³` RMSE scale.

## Slide 10 — Statistical Analysis & Limitations
- **Chart:** `outputs/figures/statistical_significance.png` (Sensor-blocked Friedman `N=8` sensors, `lstm @ 90%`, `kriging` rank `#1` = `1.625`, `p = 0.0930`).
- **Limitations:** `staged_exploratory` tuning budgets, `20` empty `60%`/`30%` cells, `N=8` spatial station power, `cnn` `log_duan` extrapolation outlier (`453,631.4`).

## Slide 11 — Conclusions & Future Work
- **Conclusions:** Leakage-controlled, reproducible framework (`84/84` tests); fair common-target & QC diagnostics explain apparent discrepancies with Chowdhury et al. (2026).
- **Future Work:** Cluster execution of exhaustive RF (`960`) & XGBoost (`61,440`) grids, `200`-epoch DL runs, and 5-seed Table 12 LSTM tests.
