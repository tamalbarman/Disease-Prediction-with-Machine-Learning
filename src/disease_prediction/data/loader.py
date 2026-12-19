"""Data loading, cleaning, and schema validation utilities."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from disease_prediction.config import DiseaseConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSummary:
    """Summary statistics of a loaded & validated dataset."""

    disease_key: str
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    num_features: int
    positive_count: int
    negative_count: int
    missing_values_after_clean: int
    dataset_sha256: str = ""
    num_groups: int | None = None

    @property
    def positive_rate(self) -> float:
        total = self.positive_count + self.negative_count
        return self.positive_count / total if total else 0.0


def load_dataset_with_groups(
    config: DiseaseConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, DatasetSummary]:
    """Load CSV dataset, normalize columns, deduplicate, extract optional groups, and validate.

    Returns:
        X: Feature DataFrame with columns ordered per ``config.feature_names``.
        y: Binary integer target Series (0 or 1).
        groups: Optional Series of entity/subject IDs aligned with ``X`` when
            ``config.group_column`` is configured; otherwise ``None``.
        summary: ``DatasetSummary`` with data quality counts and ``dataset_sha256``.
    """
    path = config.dataset_path
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found for '{config.key}': {path}")

    dataset_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_csv(path)
    raw_rows = len(df)

    # Normalize column names (fixes trailing spaces like 'FATIGUE ', 'ALLERGY ')
    df.columns = [str(c).strip() for c in df.columns]

    # Extract optional group identifier BEFORE dropping ID columns
    group_series: pd.Series | None = None
    if config.group_column and config.group_column in df.columns:
        raw_groups = df[config.group_column].astype(str).str.strip()
        if config.group_regex:
            pattern = re.compile(config.group_regex)
            group_series = raw_groups.map(
                lambda val: pattern.match(val).group(1) if pattern.match(val) else val
            )
        else:
            group_series = raw_groups

    # Drop empty trailing-comma columns (e.g., 'Unnamed: 32' or '') and configured ID columns
    unnamed_cols = [c for c in df.columns if c == "" or c.startswith("Unnamed:")]
    cols_to_drop = set(unnamed_cols) | set(config.drop_columns)
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    if existing_drops:
        df = df.drop(columns=existing_drops)

    if config.target_column not in df.columns:
        raise ValueError(
            f"Target column '{config.target_column}' missing in {path}. "
            f"Found columns: {list(df.columns)}"
        )

    # Deduplicate before splitting to prevent train/test data leakage
    duplicates_removed = 0
    if config.deduplicate:
        before = len(df)
        keep_mask = ~df.duplicated()
        df = df.loc[keep_mask].reset_index(drop=True)
        if group_series is not None:
            group_series = group_series.loc[keep_mask].reset_index(drop=True)
        duplicates_removed = before - len(df)
        if duplicates_removed > 0:
            logger.info(
                "Removed %d duplicate rows from '%s' dataset.",
                duplicates_removed,
                config.key,
            )

    # Validate all expected features exist
    missing_features = [f for f in config.feature_names if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Dataset '{config.key}' is missing expected feature columns: {missing_features}"
        )

    X = df[config.feature_names].copy()

    # Replace domain-specific impossible zeros with NaN so imputer handles them inside CV
    for col in config.zero_as_nan_columns:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)

    # Encode target column cleanly
    y_raw = df[config.target_column]
    if config.target_mapping is not None:
        y_mapped = y_raw.astype(str).str.strip().map(config.target_mapping)
        if y_mapped.isna().any():
            unmapped = y_raw[y_mapped.isna()].unique().tolist()
            raise ValueError(
                f"Unmapped target values in '{config.key}': {unmapped}"
            )
        y = y_mapped.astype(int)
    else:
        y = y_raw.astype(int)

    unique_targets = set(y.unique().tolist())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Expected binary target {{0, 1}}, got {unique_targets}")

    pos_count = int((y == 1).sum())
    neg_count = int((y == 0).sum())
    missing_count = int(X.isna().sum().sum())
    num_groups = int(group_series.nunique()) if group_series is not None else None

    summary = DatasetSummary(
        disease_key=config.key,
        raw_rows=raw_rows,
        clean_rows=len(X),
        duplicates_removed=duplicates_removed,
        num_features=X.shape[1],
        positive_count=pos_count,
        negative_count=neg_count,
        missing_values_after_clean=missing_count,
        dataset_sha256=dataset_sha256,
        num_groups=num_groups,
    )
    return X, y, group_series, summary


def load_and_validate_dataset(
    config: DiseaseConfig,
) -> tuple[pd.DataFrame, pd.Series, DatasetSummary]:
    """Load CSV dataset, normalize columns, deduplicate, and validate schema.

    Returns:
        X: Feature DataFrame with columns ordered per ``config.feature_names``.
        y: Binary integer target Series (0 or 1).
        summary: ``DatasetSummary`` with data quality counts.
    """
    X, y, _groups, summary = load_dataset_with_groups(config)
    return X, y, summary
