# Stage 2 Integration, Data Retention, and QC Sensitivity Report

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna`  
**Integrated Commits:** `member3-classical` (`271f288`) and `member4-deep-learning` (`def9d59`) onto `b8d5501`

---

## 1. Branch Integration & Combined Testing
- Both `member3-classical` (`271f288`) and `member4-deep-learning` (`def9d59`) descended cleanly from `b8d5501` and merged into `krishna` with zero conflicts.
- Dependencies pinned in [`pyproject.toml`](../pyproject.toml) and [`requirements.txt`](../requirements.txt): `scikit-learn==1.7.2`, `xgboost==3.2.0`, `torch>=2.11.0` (local `2.11.0+cu128` on RTX 3050 6 GB).
- **Combined test suite (`python -m unittest discover -s tests -v`):** **80/80 passed** in `45.151s` (`OK`), covering all Member 1, Member 2, shared protocol, Member 3, Member 4, and cross-model integration/resume tests (`tests/test_integration.py`).
- **Real-data pilot (`avail=0.9`, `imputation="mean"`, 2 sensors `24481` + `24491`):** All 5 models (`rf`, `xgboost`, `cnn`, `lstm`, `lstm_am`) completed on identical aligned test targets (`n=4805`, pilot RMSE `79.25`–`106.74 µg/m³` due to `24491` raw Channel B spikes).

---

## 2. Critical Data Retention Investigation (AQMS `1224` Missing Wind)

Baseline canonical dataset (`atm_mean`): `135,619` observed rows overall, `26,258` genuine observed rows in the final 20% chronological test period.

| Strategy | Total Valid Windows | Test Targets | % of Orig Test Obs | All 8 Sensors Represented? | `52583` Test Targets | `53221` Test Targets |
|---|---:|---:|---:|:---:|---:|---:|
| **A. Current (`drop_incomplete_windows`)** | `118,126` | `18,625` | `70.93%` | **No** | **`0`** | **`0`** |
| **B. Drop wind speed & direction** | `132,256` | `25,601` | `97.50%` | Yes | `3,401` | `3,152` |
| **C. Leakage-safe meteo imputation** *(per-timestamp spatial mean + train-only median fallback)* | `133,716` | `25,728` | **`97.98%`** | **Yes** | **`3,426`** | **`3,177`** |
| **D. Circular wind (`sin`/`cos` + missing flag)** | `133,716` | `25,728` | `97.98%` | Yes | `3,426` | `3,177` |

**Recommendation:** Adopt **Strategy C (leakage-safe meteorological imputation)** as the primary real-data strategy because it preserves all 8 paper features (`pm25`, 4 meteo, 3 geo), retains `97.98%` of genuine test targets across all 8 sensors, and uses zero test-period leakage into training statistics. Preserve **Strategy A** (`drop_incomplete_windows`) as a documented sensitivity comparison.

---

## 3. PM₂.₅ Channel QC Sensitivity Investigation

| Variant | Valid Obs | QC Missingness Added | Test Targets (Policy A) | Global Mean / Median / Std / Max (µg/m³) | Sensor `24491` Obs / Mean / Max (µg/m³) |
|---|---:|---:|---:|---|---|
| **`atm_raw`** *(provisional primary)* | `135,619` | `0` (`0.00%`) | `18,625` | `19.838` / `7.35` / `80.973` / `1724.7` | `17,443` / `45.425` / `1724.7` |
| **`cf1_raw`** | `135,619` | `0` (`0.00%`) | `18,625` | `24.959` / `7.40` / `121.331` / `2588.1` | `17,443` / `63.350` / `2588.1` |
| **`atm_qc`** *(`\|A-B\|<=50`, `<=500`)* | `135,297` | `322` (`0.24%`) | `18,286` | `15.850` / `7.30` / `26.625` / `446.0` | `17,398` / `16.668` / `353.0` |
| **`cf1_qc`** *(`\|A-B\|<=50`, `<=500`)* | `134,961` | `658` (`0.49%`) | `18,183` | `18.460` / `7.30` / `36.683` / `497.9` | `17,368` / `19.940` / `497.0` |

**Recommendation:** Retain `atm_raw` as the raw-faithful baseline and **require an `atm_qc` sensitivity arm** (`|A-B| <= 50 µg/m³`, `<= 500 µg/m³`), because removing just `0.24%` of extreme Channel B saturation faults reduces `24491`'s mean from `45.425` to `16.668 µg/m³` and global std from `80.973` to `26.625 µg/m³`.

---

## 4. Experiment Runner & Computational Feasibility
- **Runner:** [`scripts/run_experiments.py`](../scripts/run_experiments.py) supports `--models`, `--imputations`, `--availabilities`, `--scale`, `--seeds`, `--synthetic`, `--max-sensors`, `--overwrite`, and `--dry-run`, with automatic resume/skip for completed runs and isolated failure logging.
- **Estimated compute per condition (`~133k` rows, RTX 3050 6 GB + CPU):**
  - **RF (`960 × 5 = 4,800` fits):** ~`3–6 min`/condition (~`36–72 min` for 12 conditions).
  - **XGBoost (`staged`: `24 × 5 = 120` fits, `hist`):** ~`1–3 min`/condition (~`12–36 min` for 12 conditions); **`exhaustive` (`61,440 × 5 = 307,200` fits):** ~`40–80+ hours`/condition (computationally prohibitive without multi-GPU cluster; never label `staged` as exhaustive reproduction).
  - **CNN / BiLSTM / LSTM-AM (RTX 3050 CUDA, `<= 200` epochs, patience `10`):** ~`1–4 min`/condition (~`15–45 min` per model across 12 conditions).

---

## 5. Readiness Gate Before Full 60-Condition Matrix
**Ready for execution once the team approves:**
1. Enabling **Strategy C** (leakage-safe meteorological imputation) in `src/experiments/protocol.py` so `52583` and `53221` are not dropped from test evaluation.
2. Including the **`atm_qc` sensitivity arm** alongside `atm_raw`.
3. Running XGBoost in **`staged`** exploratory mode (with exact paper grid preserved in `configs/models.yaml`).
