"""Tests for dataset loading, cleaning, deduplication, and schema validation."""

import pytest

from disease_prediction.config import DISEASE_CONFIGS
from disease_prediction.data.loader import load_and_validate_dataset, load_dataset_with_groups


@pytest.mark.parametrize("disease_key", list(DISEASE_CONFIGS.keys()))
def test_load_and_validate_all_datasets(disease_key: str) -> None:
    config = DISEASE_CONFIGS[disease_key]
    X, y, summary = load_and_validate_dataset(config)

    assert len(X) == len(y) == summary.clean_rows
    assert summary.clean_rows > 0
    assert list(X.columns) == config.feature_names
    assert set(y.unique()).issubset({0, 1})
    assert "id" not in X.columns
    assert "name" not in X.columns
    assert all(col == col.strip() for col in X.columns)


def test_heart_disease_deduplicated() -> None:
    cfg = DISEASE_CONFIGS["heart_disease"]
    _, _, summary = load_and_validate_dataset(cfg)
    assert summary.duplicates_removed > 0
    assert summary.clean_rows < summary.raw_rows


def test_diabetes_zero_as_nan_handling() -> None:
    cfg = DISEASE_CONFIGS["diabetes"]
    X, _, summary = load_and_validate_dataset(cfg)
    assert summary.missing_values_after_clean > 0
    for col in cfg.zero_as_nan_columns:
        assert (X[col].dropna() != 0).all()


def test_dataset_sha256_and_parkinsons_groups() -> None:
    cfg = DISEASE_CONFIGS["parkinsons"]
    X, y, groups, summary = load_dataset_with_groups(cfg)
    assert len(summary.dataset_sha256) == 64
    assert groups is not None
    assert len(groups) == len(X) == len(y)
    assert summary.num_groups is not None
    assert 0 < summary.num_groups < len(X)
