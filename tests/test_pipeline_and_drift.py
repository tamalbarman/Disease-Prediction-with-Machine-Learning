"""Tests for preprocessing pipelines and drift monitoring."""

import numpy as np
import pandas as pd

from disease_prediction.config import DISEASE_CONFIGS
from disease_prediction.monitoring.drift import (
    check_dataframe_drift,
    check_input_drift,
    compute_batch_drift_report,
    compute_ks_statistic,
    compute_psi,
    compute_reference_stats,
)
from disease_prediction.pipelines.builder import build_preprocessor


def test_preprocessor_handles_mixed_types_and_missing_values() -> None:
    cfg = DISEASE_CONFIGS["lung_cancer"]
    pre = build_preprocessor(cfg)

    row1 = {f.name: f.default for f in cfg.features}
    row2 = {f.name: np.nan for f in cfg.features}
    row2["GENDER"] = "F"
    df = pd.DataFrame([row1, row2])

    transformed = pre.fit_transform(df)
    assert isinstance(transformed, pd.DataFrame)
    assert transformed.shape[0] == 2
    assert "AGE" in transformed.columns
    assert not transformed.isna().any().any()


def test_drift_detection_flags_outliers_and_unseen_categories() -> None:
    cfg = DISEASE_CONFIGS["lung_cancer"]
    base = {f.name: f.default for f in cfg.features}
    df = pd.DataFrame([base, {**base, "AGE": 65, "GENDER": "F"}])
    stats = compute_reference_stats(df, cfg)

    in_dist = check_input_drift(base, stats)
    assert in_dist == []

    out_dist = check_input_drift({**base, "AGE": 250, "GENDER": "UNKNOWN"}, stats)
    assert len(out_dist) >= 2
    assert any("AGE" in w for w in out_dist)
    assert any("GENDER" in w for w in out_dist)

    batch_warnings = check_dataframe_drift(
        pd.DataFrame([base, {**base, "AGE": 250}]),
        stats,
    )
    assert batch_warnings[0] == []
    assert any("AGE" in w for w in batch_warnings[1])


def test_psi_ks_and_batch_drift_report() -> None:
    cfg = DISEASE_CONFIGS["diabetes"]
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame(
        {
            f.name: rng.normal(
                loc=float(f.default or 1.0),
                scale=max(abs(float(f.default or 1.0)) * 0.1, 1.0),
                size=120,
            )
            for f in cfg.features
        }
    )
    same_df = ref_df.sample(frac=0.5, random_state=7).reset_index(drop=True)
    shifted_df = ref_df.copy()
    shifted_df["Glucose"] = shifted_df["Glucose"] + 80.0

    assert compute_psi(ref_df["Glucose"], same_df["Glucose"]) < 0.15
    assert compute_psi(ref_df["Glucose"], shifted_df["Glucose"]) >= 0.25
    assert compute_ks_statistic(ref_df["Glucose"], shifted_df["Glucose"]) > 0.5

    report = compute_batch_drift_report(ref_df, shifted_df, cfg)
    assert report["drift_detected"] is True
    assert "Glucose" in report["drifted_features"]
