"""Structured logging and JSON run-metadata helpers."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured stream logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def save_run_log(log_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write structured experiment metadata/log JSON to disk."""
    dest = Path(log_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    enriched = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    dest.write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    return dest
