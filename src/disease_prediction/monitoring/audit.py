"""Lightweight SQLite prediction audit logging and monitoring utilities."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from disease_prediction.config import ARTIFACTS_DIR

DEFAULT_AUDIT_DB = ARTIFACTS_DIR / "audit_log.sqlite3"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            disease_key TEXT NOT NULL,
            model_name TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            drift_warning_count INTEGER NOT NULL,
            features_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def log_prediction_event(
    disease_key: str,
    model_name: str,
    prediction: int,
    probability: float,
    risk_level: str,
    drift_warnings: list[str],
    features: dict[str, Any],
    db_path: Path = DEFAULT_AUDIT_DB,
) -> None:
    """Persist an inference event to the SQLite audit log.

    Args:
        disease_key: Target disease module key.
        model_name: Name of the serving model.
        prediction: Binary prediction (0 or 1).
        probability: Calibrated positive class probability.
        risk_level: Risk tier (``Low``, ``Moderate``, or ``High``).
        drift_warnings: List of drift warnings emitted for the input.
        features: Input feature dictionary.
        db_path: Path to the SQLite audit database.
    """
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_audit (
                timestamp_utc, disease_key, model_name, prediction,
                probability, risk_level, drift_warning_count, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                disease_key,
                model_name,
                prediction,
                probability,
                risk_level,
                len(drift_warnings),
                json.dumps(features, default=str),
            ),
        )
        conn.commit()


def get_audit_summary(
    disease_key: str | None = None,
    db_path: Path = DEFAULT_AUDIT_DB,
) -> dict[str, Any]:
    """Return aggregated prediction counts and drift statistics from the audit log.

    Args:
        disease_key: Optional disease filter; returns all diseases when omitted.
        db_path: Path to the SQLite audit database.

    Returns:
        Dictionary with ``total_predictions``, ``positive_rate``, and ``drift_flagged_count``.
    """
    if not db_path.exists():
        return {"total_predictions": 0, "positive_rate": 0.0, "drift_flagged_count": 0}

    with _connect(db_path) as conn:
        if disease_key:
            row = conn.execute(
                """
                SELECT COUNT(*), COALESCE(AVG(prediction), 0.0),
                       COALESCE(SUM(CASE WHEN drift_warning_count > 0 THEN 1 ELSE 0 END), 0)
                FROM prediction_audit WHERE disease_key = ?
                """,
                (disease_key,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COUNT(*), COALESCE(AVG(prediction), 0.0),
                       COALESCE(SUM(CASE WHEN drift_warning_count > 0 THEN 1 ELSE 0 END), 0)
                FROM prediction_audit
                """
            ).fetchone()

    total, pos_rate, drift_count = row or (0, 0.0, 0)
    return {
        "total_predictions": int(total),
        "positive_rate": round(float(pos_rate), 4),
        "drift_flagged_count": int(drift_count),
    }
