# Shared Resources Guide for Members 3 and 4

**Project:** *PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data* — Chowdhury et al. (2026), *Scientific Reports*  
**Source Branch:** `krishna` (`origin/krishna`)  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)

---

## 1. Getting Started from GitHub

Pull or clone the `krishna` branch (do **not** merge into `main` prematurely):

```bash
git fetch origin
git checkout krishna
git pull origin krishna
```

All shared datasets, metadata, configurations, Member 1 & 2 code, tests, and handover docs are tracked on `krishna`. Raw AQMS and PurpleAir downloads (`data/raw/`) remain excluded from Git and are not required by Members 3 or 4.

---

## 2. Research Dataset vs. Synthetic Integration Dataset

| Dataset | Path | Size / Shape | Purpose |
|---|---|---|---|
| **Actual Research Dataset (Wide)** | [`data/processed/edmonton_pm25_aqms_2023_2024_wide.csv`](../data/processed/edmonton_pm25_aqms_2023_2024_wide.csv) | 25.08 MB (`140,352` rows × `26` cols) | **Primary research input** (`8` Edmonton PurpleAir sensors × `17,544` UTC hours, `2023-01-01` to `2024-12-31`) |
| **Synthetic Integration Dataset** | [`data/synthetic/synthetic_pm25_90d.csv`](../data/synthetic/synthetic_pm25_90d.csv) | 1.66 MB (`17,280` rows × `12` cols) | **Software integration testing ONLY** (`8` synthetic sensors × `90` days). **Never** use for paper reproduction results |

---

## 3. Canonical 12-Column Schema and Wide-Dataset Mapping

The shared canonical schema enforced by [`src/common/schema.py`](../src/common/schema.py) (`validate_processed_data`, `load_processed_data`) contains 12 columns:

| Column | Dtype | Meaning |
|---|---|---|
| `timestamp` | `datetime64[ns, UTC]` | Hourly UTC timestamp *(provisional timezone convention)* |
| `sensor_id` | `string` | PurpleAir sensor ID (`24481`, `24491`, `24513`, `27709`, `52583`, `53143`, `53221`, `53321`) |
| `aqms_id` | `string` | Canonical Alberta AQMS station ID (`1224`, `1722`, `1724`, `1726`) |
| `pm25` | `float64` | Hourly PM₂.₅ (µg/m³); `NaN` when missing (never `0.0`) |
| `temperature_c` | `float64` | AQMS outdoor air temperature (°C); `NaN` when missing |
| `relative_humidity_pct` | `float64` | AQMS relative humidity (%); `NaN` when missing |
| `wind_speed_mps` | `float64` | AQMS wind speed (m/s, converted from km/hr ÷ 3.6); `NaN` when missing |
| `wind_direction_deg` | `float64` | AQMS wind direction (degrees, 0–360); `NaN` when missing |
| `latitude` | `float64` | Sensor latitude (degrees) |
| `longitude` | `float64` | Sensor longitude (degrees) |
| `altitude_m` | `float64` | Sensor altitude (m, converted from ft × 0.3048) |
| `pm25_observed` | `bool` | Immutable indicator of whether `pm25` was genuinely observed in the original source data |

Because Chowdhury et al. (2026) do not resolve which PurpleAir PM₂.₅ variant (`atm` vs. `cf_1`) or A/B channel aggregation rule was used, the wide research CSV preserves all four raw channels (`pm25_atm_a`, `pm25_atm_b`, `pm25_cf_1_a`, `pm25_cf_1_b`), their individual `*_observed` flags, and A/B differences (`pm25_atm_ab_diff`, `pm25_cf_1_ab_diff`). See [`docs/MEMBER_1_DATA_DICTIONARY.md`](MEMBER_1_DATA_DICTIONARY.md) for all 26 columns.

---

## 4. Supporting Metadata and Provenance Files

- [`data/interim/sensor_metadata_table.csv`](../data/interim/sensor_metadata_table.csv) — PurpleAir coordinates, original altitude (ft) and converted altitude (m), hardware/firmware metadata, and AQMS station pairings (`8` rows).
- [`data/interim/aqms_handoff_mapping.csv`](../data/interim/aqms_handoff_mapping.csv) — Historical Alberta AQMS station ID handoffs (`1530→1722`, `1029→1726`, `1671→1724`, `1224→1224` on `2024-03-01`) (`7` rows).
- [`data/processed/preprocessing_manifest.json`](../data/processed/preprocessing_manifest.json) — Input files, conversions, timezone, row counts, and PM₂.₅ variant ambiguity record.
- [`data/processed/data_quality_report.json`](../data/processed/data_quality_report.json) — Per-sensor and per-AQMS missingness, channel discrepancies, and join validation (`0` failed/ambiguous joins).

---

## 5. Dependency Installation

Python `>=3.10` is required. From the repository root:

```bash
pip install -r requirements.txt
# or editable install from pyproject.toml:
pip install -e .
```

Core shared dependencies: `numpy==2.2.6`, `pandas==2.3.3`, `PyYAML==6.0.3`, `requests==2.34.2`, `scipy==1.15.3`. Members 3 and 4 should add their own modeling dependencies (e.g., `scikit-learn`, `xgboost`, `torch`) cleanly without breaking existing pins.

---

## 6. Loading Configuration and Datasets

```python
import pandas as pd
from src.common.config import load_config
from src.common.schema import load_processed_data, validate_processed_data

cfg = load_config()  # merges configs/base.yaml, configs/data.yaml, configs/missingness.yaml

# 1. Synthetic integration dataset (12-column canonical schema):
syn_df = load_processed_data("data/synthetic/synthetic_pm25_90d.csv", timezone=cfg["data"]["timezone"], stage="raw")

# 2. Real research wide dataset (26 columns):
wide_df = pd.read_csv(
    "data/processed/edmonton_pm25_aqms_2023_2024_wide.csv",
    dtype={"sensor_id": "string", "aqms_id": "string", "aqms_source_station_id": "string"},
    parse_dates=["timestamp"],
)
```

Before passing `wide_df` into Member 2's masking/imputation pipeline, project it into the 12-column canonical schema using the team-agreed PM₂.₅ channel rule (e.g., setting `pm25` and `pm25_observed = pm25.notna()`), then verify with `validate_processed_data(canonical_df, stage="raw")`.

---

## 7. Using Missingness Simulation and Imputation Modules

```python
from src.missingness.masks import generate_missing_mask, apply_missing_mask
from src.missingness.imputation import impute_pm25, impute_pm25_with_diagnostics

seed = cfg["missingness"]["seed"]  # 42
mask = generate_missing_mask(raw_df, availability=0.9, seed=seed, config=cfg)
masked_df = apply_missing_mask(raw_df, mask)
validate_processed_data(masked_df, stage="masked")

# Run across all four imputation conditions using the exact same mask:
for method in cfg["missingness"]["imputation_methods"]:  # ["none", "mean", "knn", "kriging"]
    imputed_df, diag = impute_pm25_with_diagnostics(masked_df, method=method, config=cfg)
    validate_processed_data(imputed_df, stage="imputed")
```

Configuration is controlled centrally in [`configs/missingness.yaml`](../configs/missingness.yaml) (availability levels `[0.9, 0.6, 0.3]`, `none` deletion policies, `mean` 50% sensor threshold, `knn` Haversine settings, and `kriging` Ordinary Kriging settings).

---

## 8. Handover and Methodology Documentation

- [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md) — Authoritative 4-member architecture, shared interfaces, and Stage 1/2 rules.
- [`docs/MEMBER_1_FINAL_HANDOVER.md`](MEMBER_1_FINAL_HANDOVER.md) — Data acquisition, AQMS handoffs, channel audit (`24491`, `53143`, `53221`, `24513` A/B spikes), and quality findings.
- [`docs/MEMBER_1_DATA_DICTIONARY.md`](MEMBER_1_DATA_DICTIONARY.md) — Complete column-level dictionary for the 26-column wide CSV and 12-column canonical schema.
- [`docs/MEMBER_2_HANDOVER.md`](MEMBER_2_HANDOVER.md) — Missingness simulation, imputation algorithms, diagnostics schema, and leakage audit.

---

## 9. Known Ambiguities, Assumptions, and Critical Precautions

1. **`pm25_observed` immutability:** `pm25_observed` records original source-data availability. Never overwrite it during masking or imputation.
2. **Ground-truth evaluation rule:** Never evaluate model predictions against imputed PM₂.₅ values. Always evaluate against genuine unmasked observations (`pm25_observed == True`).
3. **Target alignment across conditions:** `none` drops missing rows and `mean`/`knn`/`kriging` can leave different residual `NaN` counts at 30% availability. Align predictions and ground truth strictly by `(sensor_id, target_timestamp)`.
4. **Shared masks across model families:** Reuse the exact same `mask` DataFrame across Member 3 (RF, XGBoost) and Member 4 (CNN, BiLSTM, LSTM-AM) for every `(availability, seed)` condition.
5. **Kriging variogram leakage precaution:** `kriging.variogram_fitting="pooled_empirical_ols"` fits one global variogram across all timestamps in the passed DataFrame. **Do not** fit global Kriging variograms on combined train+test data; fit on training-split data only or set `variogram_fitting="per_timestamp_ols"`.
6. **Chronological ordering:** Preserve strict chronological ordering per sensor when constructing lag/sequence windows and temporal train/validation/test splits.
7. **Reproducibility:** Record all random seeds, config overrides, and experiment outputs under `outputs/metrics/` and `outputs/predictions/` (note `outputs/predictions/` and `outputs/logs/` are gitignored).
8. **Unresolved paper ambiguities (require explicit team agreement):**
   - Final PM₂.₅ channel selection rule (`pm25_atm_a`/`b` vs. `pm25_cf_1_a`/`b` and A/B divergence handling).
   - `UTC` is currently a provisional engineering timezone convention (Alberta AQMS source uses fixed `MST = UTC-7`).
   - Availability levels (`90%`, `60%`, `30%` availability vs. missingness prose) and `none` deletion scope (`drop_missing_pm25_rows` default).
   - Do **not** silently resolve paper ambiguities in code; document any chosen protocol explicitly.
