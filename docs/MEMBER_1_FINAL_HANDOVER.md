# Member 1 Final Handover — Data Acquisition and Preprocessing

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Workstream:** Member 1 (Data Acquisition and Preprocessing)  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)

---

## 1. Member 1 Scope and Completed Responsibilities

Member 1 completed all data acquisition, schema standardization, alignment, and validation deliverables:
- Centralized configuration ([`configs/base.yaml`](../configs/base.yaml), [`configs/data.yaml`](../configs/data.yaml)) and config loader ([`src/common/config.py`](../src/common/config.py)).
- Canonical 12-column schema, stage-aware validator (`raw`, `masked`, `imputed`), and coverage reporting ([`src/common/schema.py`](../src/common/schema.py), [`src/data/validate.py`](../src/data/validate.py)).
- Reproducible 90-day synthetic integration dataset (`17,280` rows) for cross-member testing ([`data/synthetic/synthetic_pm25_90d.csv`](../data/synthetic/synthetic_pm25_90d.csv)).
- Full 2023–2024 Alberta AQMS historical acquisition (`7` station-ID segments, `100%` UTC spine coverage).
- Full 2023–2024 PurpleAir metadata (`8` sensors) and historical acquisition (`40/40` chunks, `135,619` returned records, `542,556` estimated API points under `600,000` ceiling).
- Time-aligned wide canonical dataset (`140,352` rows × `26` columns), metadata/handoff tables, preprocessing manifest, and data-quality report.

---

## 2. Repository Structure and Important Scripts

- **Configuration:** `configs/base.yaml`, `configs/data.yaml`
- **Shared Core:** `src/common/config.py`, `src/common/schema.py`
- **Member 1 Modules:**
  - `src/data/download_aqms.py` — Alberta DMP client, fixed-MST parser, sample/full downloader, audit tool
  - `src/data/download_purpleair.py` — PurpleAir API v1 client, 180-day chunking, resumable full downloader, budget guard (`--max-points`)
  - `src/data/preprocess.py` — PurpleAir–AQMS alignment, unit conversions, wide dataset builder & validator
  - `src/data/validate.py` — Stage-aware canonical validator & coverage summary CLI
  - `src/data/synthetic.py` — Deterministic synthetic integration dataset generator
- **CLI Scripts:** `scripts/generate_synthetic.py`, `scripts/run_preprocessing.py`
- **Tests:** `tests/test_data.py`, `tests/test_aqms.py`, `tests/test_purpleair.py`, `tests/test_preprocess.py`

---

## 3. Raw Data Locations and Acquisition Details

All raw, interim, and processed data directories are excluded from Git in [`.gitignore`](../.gitignore):
- **AQMS Full Raw (`data/raw/aqms/full/`):** 7 unmodified Alberta Data Management Platform CSV exports + `manifest.json` (queried `2022-12-31` to `2024-12-31` MST to cover `2023-01-01T00:00:00Z`–`2024-12-31T23:00:00Z`).
- **PurpleAir Metadata (`data/raw/purpleair/metadata/`):** 8 raw sensor JSONs + `manifest.json`.
- **PurpleAir Full Raw (`data/raw/purpleair/full/`):** 40 raw JSON chunks (`8` sensors × `5` chunks of `<= 180` days, `average=60`, Option C fields) + `manifest.json`.
- **Processed Outputs (`data/processed/`, `data/interim/`):**
  - `data/processed/edmonton_pm25_aqms_2023_2024_wide.csv` (`140,352` rows × `26` columns)
  - `data/processed/preprocessing_manifest.json`
  - `data/processed/data_quality_report.json`
  - `data/interim/sensor_metadata_table.csv`
  - `data/interim/aqms_handoff_mapping.csv`

---

## 4. Canonical Dataset Schema and Column Definitions

- The 12-column downstream model interface (`CANONICAL_COLUMNS`) in `src/common/schema.py` is preserved unchanged (`timestamp`, `sensor_id`, `aqms_id`, `pm25`, `temperature_c`, `relative_humidity_pct`, `wind_speed_mps`, `wind_direction_deg`, `latitude`, `longitude`, `altitude_m`, `pm25_observed`).
- Because the paper does not unambiguously resolve the PurpleAir PM₂.₅ variant/channel rule, Member 1 outputs the 26-column wide master dataset `data/processed/edmonton_pm25_aqms_2023_2024_wide.csv` retaining all 4 raw channels independently. See [`docs/MEMBER_1_DATA_DICTIONARY.md`](MEMBER_1_DATA_DICTIONARY.md) for full column definitions.

---

## 5. Sensor-to-AQMS Mappings

| PurpleAir ID | Sensor Name | Canonical AQMS ID | AQMS Station | Distance (km) | Lat, Lon | Altitude (ft → m) |
|---|---|---:|---|---:|---|---:|
| `27709` | `ACA_Lions Park` | `1722` | St. Albert | 1.299 | `53.629276, -113.63121` | `2152.0 → 655.9296` |
| `52583` | `ACA_RAC` | `1224` | Edmonton McIntyre | 0.505 | `53.48924, -113.45945` | `2223.0 → 677.5704` |
| `24481` | `AQSU-5226` | `1726` | Edmonton East | 3.980 | `53.528072, -113.41634` | `2181.0 → 664.7688` |
| `24491` | `AQSU-D34F` | `1724` | Edmonton McCauley | 3.046 | `53.53523, -113.446594` | `2188.0 → 666.9024` |
| `24513` | `AQSU-D341` | `1724` | Edmonton McCauley | 3.678 | `53.532578, -113.43812` | `2190.0 → 667.5120` |
| `53143` | `ACA_HeritageLakes` | `1722` | St. Albert | 2.145 | `53.609863, -113.62693` | `2253.0 → 686.7144` |
| `53221` | `ACA_ArgyllCL` | `1224` | Edmonton McIntyre | 2.164 | `53.505424, -113.46344` | `2208.0 → 672.9984` |
| `53321` | `ACA_PrinceRupert` | `1724` | Edmonton McCauley | 2.495 | `53.560955, -113.51841` | `2188.0 → 666.9024` |

---

## 6. AQMS Station Handoff Rules

Three stations transferred from **GoA EMSD** (Operator `5`) to **Alberta Capital Airshed** (Operator `6`) on **`2024-03-01` MST (`2024-03-01T07:00:00Z`)**:
- **St. Albert (`1722`):** `1530` through `2024-02-29 23:00 MST` (`2024-03-01T06:00Z`) → `1722` from `2024-03-01 00:00 MST` (`2024-03-01T07:00Z`).
- **Edmonton East (`1726`):** `1029` through `2024-02-29 23:00 MST` → `1726` from `2024-03-01 00:00 MST`.
- **Edmonton McCauley (`1724`):** `1671` through `2024-02-29 23:00 MST` → `1724` from `2024-03-01 00:00 MST`.
- **Edmonton McIntyre (`1224`):** `1224` continuous across the full 2023–2024 window.
- Handoffs have `0` gap hours and `0` overlap hours; `aqms_source_station_id` records the exact source ID per row.

---

## 7. Missingness and Data-Quality Findings

- **PurpleAir coverage:** `135,619 / 140,352` hours (`96.63%` overall; per-sensor `90.29%` on `53221` to `99.86%` on `24513`), `0` intra-row nulls in returned records. Sensor `53321`'s final returned hour is `2024-12-30T05:00:00Z` (genuine ~42h outage, verified against chunk 5 raw JSON).
- **AQMS meteorology missingness:**
  - `1224` (Edmonton McIntyre, affecting `52583` & `53221`): `wind_speed_mps` and `wind_direction_deg` are **`37.813%` missing** (`6,634` hours); `temperature_c` and `relative_humidity_pct` are `0.046%` missing.
  - `1722`, `1724`, `1726`: `< 0.62%` missing across all 4 meteorological variables.
  - Original AQMS quality flags (`aqms_*_flag`) are preserved without silent filtering.

---

## 8. PurpleAir PM₂.₅ Channel Findings

- **`24481`, `27709`, `52583`, `53321`:** Strong dual-channel agreement (Pearson `0.9787–0.9983`, Spearman `0.9817–0.9970`, median `|ATM_A - ATM_B|` `0.40–1.20 µg/m³`, `0` hours `> 500 µg/m³`).
- **`24491` (Sustained Channel B saturation/faults):** Normal median agreement (`0.90 µg/m³`, Spearman `0.9230`), but Pearson `= 0.0116` due to `275` hours `> 500 µg/m³` on `ATM_B` (hitting `~3,335 µg/m³` / `~5,004 µg/m³` `CF1_B`), `345` hours with `|A - B| > 500 µg/m³`, and a `105`-hour contiguous divergence run (`> 50 µg/m³`), pulling mean `|A - B|` to `59.22 µg/m³`.
- **`53143` (Isolated Channel B saturation spikes):** Spearman `0.9932`, median `|A - B| = 0.90 µg/m³`, with `7` isolated spike hours `> 500 µg/m³` on `ATM_B` (`max = 3,332.5 µg/m³`), lowering Pearson to `0.4705`.
- **`24513` (Single-hour spike):** Median `|A - B| = 0.50 µg/m³`, Spearman `0.9904`, with `1` isolated 1-hour spike on `ATM_B` (`1,665.5 µg/m³`).
- **`53221` (Intermittent divergence + 4 spikes `> 500`):** Median `|A - B| = 1.10 µg/m³`, signed median `0.00` (no systematic bias), Pearson `0.7971`, Spearman `0.8441`, `215` hours `> 50 µg/m³` (`max_run = 5h`, `max diff = 912.9 µg/m³`).

---

## 9. Final Measurement Strategy and Unresolved Assumptions

- **Paper ambiguity:** Chowdhury et al. (2026) do not explicitly confirm `pm2.5_atm` vs `pm2.5_cf_1`, A/B channel QC thresholds, or timezone (`UTC` vs `MST`).
- **Member 1 deliverable policy:** All 4 channel columns (`pm25_atm_a`, `pm25_atm_b`, `pm25_cf_1_a`, `pm25_cf_1_b`) and disagreement columns are preserved untouched in `edmonton_pm25_aqms_2023_2024_wide.csv`.
- **Recommended default for downstream Member 2–4 modeling (pending team sign-off):**
  1. Primary `pm25` candidate: `(pm25_atm_a + pm25_atm_b) / 2` (matching PurpleAir's outdoor atmospheric scale).
  2. Run a sensitivity comparison with A/B QC filtering (removing single-channel saturation spikes on `24491`, `53143`, `53221`, `24513`) and against `pm2.5_cf_1`.
  3. **Timezone:** `UTC` remains a documented provisional engineering convention (`timezone_is_provisional: true` in `configs/data.yaml`); AQMS fixed `MST (UTC-7)` is converted cleanly to `UTC`.

---

## 10. How to Reproduce Preprocessing

```powershell
python scripts/run_preprocessing.py
```

---

## 11. Validation and Test Commands

```powershell
python -m unittest discover -s tests -v
python -m src.data.validate data/synthetic/synthetic_pm25_90d.csv --stage raw
python -m src.data.download_aqms --audit-manifest data/raw/aqms/full/manifest.json
```

---

## 12. Input/Output Contracts for Members 2, 3, and 4

- **Canonical interface:** `load_processed_data(path: str, stage=...)` and `validate_processed_data(df, stage=...)` in `src/common/schema.py` support `stage="raw"`, `"masked"`, and `"imputed"`.
- **Immutability of `pm25_observed`:** Member 2 must **never** overwrite `pm25_observed` during masking or imputation, and must retain its separate artificial-mask DataFrame for diagnostics.
- **Synthetic integration:** Members 2–4 can immediately test against `data/synthetic/synthetic_pm25_90d.csv` (`17,280` rows, `12` canonical columns) while finalizing the single `pm25` selection rule from `edmonton_pm25_aqms_2023_2024_wide.csv`.

---

## 13. Known Limitations and Warnings

1. **`1224` wind missingness (`37.813%`):** Sensors `52583` and `53221` inherit missing AQMS wind speed/direction; do not assume complete meteorology.
2. **`24491` / `53143` / `53221` channel spikes:** Unfiltered `pm2.5_atm` mean is heavily skewed on `24491` (`~3,335 µg/m³` ceiling) unless A/B QC is applied.
3. **CSV storage:** `.csv` is used because `pyarrow`/`fastparquet` is not installed in the Python 3.10 environment.
