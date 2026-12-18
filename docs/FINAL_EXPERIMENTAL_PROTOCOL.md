# Final Experimental Protocol

**Project:** Reproduction of *"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"* — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026)  
**Branch:** `krishna` (uncommitted Stage 3 finalization)  
**Authoritative Contract:** [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](DWDM_PM25_Four_Member_Implementation_Contract.md)

---

## 1. Finalized Operational Protocol

1. **Primary PM₂.₅ Target:** Raw ATM A/B average (`pm25_channel_strategy: "atm_mean"` in [`configs/models.yaml`](../configs/models.yaml)), preserving `pm25_observed = pm25.notna()`.
2. **QC Sensitivity Arm:** QC-filtered ATM average (`ab_qc_max_diff: 50.0`, `ab_qc_max_pm25: 500.0`) run separately under `outputs/sensitivity/qc/` to isolate Channel B saturation faults on `24491`, `53143`, `53221`, and `24513`.
3. **Primary Meteorological Missing-Data Strategy (Strategy C):** `meteorology_imputation: "spatial_train_median"` implemented in [`src/experiments/protocol.py`](../src/experiments/protocol.py):
   - Scalar meteorology (`temperature_c`, `relative_humidity_pct`, `wind_speed_mps`): contemporaneous per-timestamp spatial mean across available Edmonton AQMS stations at timestamp `t`, with training-split-only median fallback.
   - Circular wind direction (`wind_direction_deg`): contemporaneous per-timestamp **circular mean** via `atan2(mean(sin θ), mean(cos θ)) mod 360`, with training-split-only circular mean fallback. Never averaged arithmetically.
   - Strategy A (`meteorology_imputation: "none"` + `drop_incomplete_windows`) is preserved as a documented sensitivity arm (`outputs/sensitivity/meteo_none/`).
4. **Feature Set & Horizon:** Exact 8 paper features (`pm25`, `temperature_c`, `relative_humidity_pct`, `wind_speed_mps`, `wind_direction_deg`, `latitude`, `longitude`, `altitude_m`), `24`-hour contiguous lookback window, `1`-hour-ahead forecast target (`t + 1`).
5. **Splitting & Leakage Controls:** Per-sensor chronological split (`68%` train, `12%` validation, `20%` test); split-boundary guard in `_prepare_window_records`; Kriging `pooled_empirical_ols` isolated per split in `run_leakage_safe_imputation`; scalers and Duan smearing factors fit on training split only.
6. **Ground-Truth Eligibility & Scale:** `evaluate_predictions` joins on `(sensor_id, target_timestamp)` against unmasked raw data and evaluates strictly on `pm25_observed == True` in original PM₂.₅ units (µg/m³).
7. **Execution Mode Transparency:** Exact paper grids (`960` RF, `61,440` XGBoost) and DL settings (`max_epochs=200`) are preserved in `configs/models.yaml`. Due to measured single-fit compute (`466.26s` per `RF(300)` fit; `3.90s` per `XGB` fit), the executed 60-cell matrix is explicitly labelled `staged_exploratory`.

---

## 2. Remaining Unresolved Paper Ambiguities
- `pm25_atm` vs. `pm25_cf_1` and A/B spike QC thresholds.
- Timezone (`UTC` provisional vs. `MST`).
- Availability vs. missingness terminology (`90%`, `60%`, `30%` availability) and random vs. block gap structure.
- Chronological vs. random 80/20 split, per-sensor `(24, 8)` vs. multi-station tensor layout, and `log(y + 1.0)` Duan smearing offset.
- LSTM-AM attention/reshape placement (`variant: "table7"` default) and PyTorch CUDA vs. TensorFlow `2.14`.
- Table 12 Nemenyi vs. prose Wilcoxon discrepancy and "additional five runs".
