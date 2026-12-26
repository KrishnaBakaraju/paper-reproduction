"""Member 3 per-sensor metrics and software versions from saved predictions.

Reads predictions only. Nothing is retrained and no saved result is changed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical import software_versions

RESULTS = REPO_ROOT / "outputs" / "classical_experiments" / "real_seed_42"
HANDOVER = REPO_ROOT / "docs" / "MEMBER_3_HANDOVER.md"
CSV_OUT = REPO_ROOT / "docs" / "member_3_per_sensor_metrics.csv"
MARKER = "\n## Per-sensor results and software versions\n"
KEYS = ["model", "availability", "imputation", "log"]


def per_sensor_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, sensor), group in predictions.groupby(["model", "sensor_id"]):
        true = group["y_true"].to_numpy(dtype=float)
        error = true - group["y_pred"].to_numpy(dtype=float)
        total = float(((true - true.mean()) ** 2).sum())
        rows.append(
            {
                "model": model,
                "sensor_id": sensor,
                "MAE": float(np.abs(error).mean()),
                "RMSE": float(np.sqrt((error**2).mean())),
                "R2": 1.0 - float((error**2).sum()) / total if total else float("nan"),
                "n_samples": len(group),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    frames = []
    for path in sorted(RESULTS.glob("availability_*/predictions.csv")):
        predictions = pd.read_csv(path, dtype={"sensor_id": str})
        table = per_sensor_metrics(predictions)
        table["availability"] = predictions["availability"].iloc[0]
        table["imputation"] = predictions["imputation"].iloc[0]
        table["log"] = "no" if "_identity_" in path.parent.name else "yes"
        frames.append(table)
    if not frames:
        print(f"No saved predictions found under {RESULTS}")
        return 1
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(CSV_OUT, index=False)
    average = full.groupby(KEYS, sort=False)[["MAE", "RMSE", "R2"]].mean().reset_index()

    lines = [
        MARKER,
        f"Full per-sensor table: `docs/{CSV_OUT.name}`. The table below is the",
        "unweighted mean over sensors. It is our own summary, not a confirmed",
        "copy of the paper's aggregation.",
        "",
        "| model | availability | method | log | MAE | RMSE | R2 |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for row in average.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.availability} | {row.imputation} | {row.log} "
            f"| {row.MAE:.4f} | {row.RMSE:.4f} | {row.R2:.4f} |"
        )
    lines += [
        "",
        "Software versions in Member 3's environment when this report was made",
        "(the saved runs did not record versions themselves):",
        "",
    ]
    lines += [f"- {name}: {version}" for name, version in software_versions().items()]

    text = HANDOVER.read_text(encoding="utf-8").split(MARKER)[0].rstrip("\n")
    HANDOVER.write_text(text + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cases read: {len(frames)}. Wrote {CSV_OUT.name} and updated the handover.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
