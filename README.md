# DWDM PM₂.₅ Research Reproduction

Reproduction of **"PM₂.₅ Performance Analysis Under Varying Imputation Strategies for Incomplete Sensor Data"** — Chowdhury, Ejaz, & Choudhury (*Scientific Reports* 16, Article 29970, 2026).

See [`docs/DWDM_PM25_Four_Member_Implementation_Contract.md`](docs/DWDM_PM25_Four_Member_Implementation_Contract.md) for the authoritative four-member specification.

## Current Milestone: Member 1 Foundation

This milestone establishes:
- **Centralized configuration:** [`configs/base.yaml`](configs/base.yaml) and [`configs/data.yaml`](configs/data.yaml), loaded via [`src/common/config.py`](src/common/config.py).
- **Canonical long-format schema & loader:** [`src/common/schema.py`](src/common/schema.py) and [`src/data/validate.py`](src/data/validate.py) implementing `load_processed_data` and `validate_processed_data`.
- **Synthetic integration dataset:** [`src/data/synthetic.py`](src/data/synthetic.py) and [`scripts/generate_synthetic.py`](scripts/generate_synthetic.py), generating `data/synthetic/synthetic_pm25_90d.csv` (17,280 rows across `PA_SYN_01`–`PA_SYN_08`).
- **Validation tests:** [`tests/test_data.py`](tests/test_data.py).

> **Important engineering conventions (not paper-confirmed):**
> - `timezone: "UTC"` is a provisional engineering convention because the paper does not clearly specify timezone or daylight-saving handling.
> - `seed: 42` is an engineering default because the paper does not specify its numeric seed.
> - `data/synthetic/synthetic_pm25_90d.csv` is **strictly synthetic software-testing data** and must never be reported as research data.

## Quick Verification

```powershell
python scripts/generate_synthetic.py
python -m src.data.validate data/synthetic/synthetic_pm25_90d.csv --stage raw
python -m unittest discover -s tests -v
```

## Canonical Schema and Stage-Aware Validation

All members share the 12-column canonical long-format schema defined in [`src/common/schema.py`](src/common/schema.py).

- **Meaning of `pm25_observed`:** A non-null boolean column recording whether `pm25` was genuinely observed in the **original** source dataset. It must **never** be overwritten during artificial masking or imputation so evaluation always targets genuine observations only.
- **Validation stages** (via the optional `stage` argument on `validate_processed_data` and `load_processed_data`, and `--stage` on `python -m src.data.validate`):
  - `raw` *(default — Member 1)*: `pm25_observed=True` requires finite non-`NaN` `pm25`; `pm25_observed=False` requires `NaN`.
  - `masked` *(Member 2 post-masking)*: originally observed rows (`pm25_observed=True`) may have `pm25=NaN` after artificial masking, while originally missing rows (`pm25_observed=False`) must still have `pm25=NaN`.
  - `imputed` *(Member 2 post-imputation; Members 3 & 4 consuming imputed data)*: `pm25` may contain finite non-negative estimates or `NaN` regardless of `pm25_observed`, while `pm25_observed` preserves original observation status.
- **Why imputed datasets may still contain `NaN` values:** Under the `none` (no-imputation) baseline, masked and originally missing rows remain `NaN`; under spatial/temporal methods (such as mean imputation requiring at least 50% available sensors at a timestamp), edge-case timestamps without sufficient neighbors can also remain `NaN`.
- **Coverage reporting:** `summarize_coverage` reports original source coverage (`observed_pm25_rows`, `missing_pm25_rows`, `pm25_coverage_pct`) separately from current `pm25` availability (`current_non_null_pm25_rows`, `current_missing_pm25_rows`, `current_pm25_availability_pct`, `imputed_originally_missing_rows`, and `originally_observed_but_currently_missing_rows`). `artificially_masked_rows` is `0` in `raw`, counts masked originally observed rows in `masked`, and is `None` (unavailable without Member 2's separate mask DataFrame) in `imputed`.
