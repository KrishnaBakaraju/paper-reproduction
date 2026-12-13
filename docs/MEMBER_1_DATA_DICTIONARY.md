# Member 1 Data Dictionary

## 1. Wide Master Dataset (`data/processed/edmonton_pm25_aqms_2023_2024_wide.csv`)

- **Rows:** `140,352` (`8` sensors × `17,544` hourly UTC timestamps `[2023-01-01T00:00:00Z, 2025-01-01T00:00:00Z)`)
- **Primary Key:** `(sensor_id, timestamp)` — guaranteed unique, sorted by `["sensor_id", "timestamp"]`.

| Column | Dtype | Unit | Source | Missing-Value Semantics |
|---|---|---|---|---|
| `timestamp` | `datetime64[ns, UTC]` (ISO-8601) | UTC *(provisional)* | Complete `1h` spine | Never null |
| `sensor_id` | `string` | ID | `configs/data.yaml` / PurpleAir | Never null |
| `sensor_name` | `string` | Text | PurpleAir metadata | Never null |
| `aqms_id` | `string` | ID | `configs/data.yaml` (canonical station) | Never null |
| `aqms_source_station_id` | `string` | ID | Alberta DMP CSV (`1530/1029/1671` pre-Mar 2024; `1722/1726/1724` post-Mar 2024; `1224` full) | Never null |
| `pm25_atm_a` | `float64` | µg/m³ | PurpleAir `/history` (`pm2.5_atm_a`) | `NaN` when absent/missing (never `0.0`) |
| `pm25_atm_b` | `float64` | µg/m³ | PurpleAir `/history` (`pm2.5_atm_b`) | `NaN` when absent/missing (never `0.0`) |
| `pm25_cf_1_a` | `float64` | µg/m³ | PurpleAir `/history` (`pm2.5_cf_1_a`) | `NaN` when absent/missing (never `0.0`) |
| `pm25_cf_1_b` | `float64` | µg/m³ | PurpleAir `/history` (`pm2.5_cf_1_b`) | `NaN` when absent/missing (never `0.0`) |
| `pm25_atm_a_observed` | `bool` | Flag | Derived (`pm25_atm_a.notna()`) | Never null; immutable original-observation indicator |
| `pm25_atm_b_observed` | `bool` | Flag | Derived (`pm25_atm_b.notna()`) | Never null; immutable original-observation indicator |
| `pm25_cf_1_a_observed` | `bool` | Flag | Derived (`pm25_cf_1_a.notna()`) | Never null; immutable original-observation indicator |
| `pm25_cf_1_b_observed` | `bool` | Flag | Derived (`pm25_cf_1_b.notna()`) | Never null; immutable original-observation indicator |
| `pm25_atm_ab_diff` | `float64` | µg/m³ | Derived (`pm25_atm_a - pm25_atm_b`) | `NaN` if either channel is `NaN` |
| `pm25_cf_1_ab_diff` | `float64` | µg/m³ | Derived (`pm25_cf_1_a - pm25_cf_1_b`) | `NaN` if either channel is `NaN` |
| `temperature_c` | `float64` | °C | Alberta DMP (`Outdoor Air Temperature`) | `NaN` when missing in AQMS |
| `relative_humidity_pct` | `float64` | % | Alberta DMP (`Relative Humidity`) | `NaN` when missing in AQMS |
| `wind_speed_mps` | `float64` | m/s | Alberta DMP (`Wind Speed`, `km/hr / 3.6`) | `NaN` when missing in AQMS (`37.813%` on `1224`) |
| `wind_direction_deg` | `float64` | degrees (`0–360`) | Alberta DMP (`Wind Direction`) | `NaN` when missing in AQMS (`37.813%` on `1224`) |
| `aqms_temp_flag` | `string / null` | Code | Alberta DMP `Flags` | `None`/empty when unflagged |
| `aqms_rh_flag` | `string / null` | Code | Alberta DMP `Flags` | `None`/empty when unflagged |
| `aqms_wsp_flag` | `string / null` | Code | Alberta DMP `Flags` | `None`/empty when unflagged |
| `aqms_wdr_flag` | `string / null` | Code | Alberta DMP `Flags` | `None`/empty when unflagged |
| `latitude` | `float64` | degrees | PurpleAir metadata | Finite sensor coordinate |
| `longitude` | `float64` | degrees | PurpleAir metadata | Finite sensor coordinate |
| `altitude_m` | `float64` | m | PurpleAir metadata (`altitude_ft * 0.3048`) | Finite sensor elevation |

---

## 2. Downstream 12-Column Canonical Schema (`src/common/schema.py`)

Used by `validate_processed_data`, `load_processed_data`, and `data/synthetic/synthetic_pm25_90d.csv`:
- `timestamp`, `sensor_id`, `aqms_id`, `pm25`, `temperature_c`, `relative_humidity_pct`, `wind_speed_mps`, `wind_direction_deg`, `latitude`, `longitude`, `altitude_m`, `pm25_observed`.
- Validation stages: `raw` (default), `masked` (allows `pm25=NaN` when `pm25_observed=True`), and `imputed` (allows estimates or residual `NaN` regardless of `pm25_observed`).
