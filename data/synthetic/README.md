# Synthetic Integration Dataset

> **WARNING:** `synthetic_pm25_90d.csv` is **exclusively synthetic data** generated for software testing, schema validation, and cross-member pipeline integration. **Never represent synthetic data as actual research results from Chowdhury et al. (2026).**

## Specifications

- **Sensors:** `PA_SYN_01` through `PA_SYN_08` (8 synthetic sensors mapped to `AQMS_SYN_01`–`AQMS_SYN_04`)
- **Duration:** 90 days hourly (`2023-01-01T00:00:00Z` onward, 2,160 hours per sensor)
- **Total rows:** 17,280 sensor-hour rows
- **Timezone:** `UTC` (provisional engineering convention; configurable in `configs/data.yaml`)
- **Seed:** `42` (configurable in `configs/data.yaml` or via `--seed`)
- **Missingness:** Deliberate point dropouts and short contiguous outages with `pm25` set to `NaN` and `pm25_observed` set to `False`

## Regenerate

```powershell
python scripts/generate_synthetic.py
```
