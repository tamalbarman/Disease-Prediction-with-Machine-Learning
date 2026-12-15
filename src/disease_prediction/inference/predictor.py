"""DataFrame-native model loading, validation, drift monitoring, and inference."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from disease_prediction.config import MODELS_DIR, DiseaseConfig, get_disease_config
from disease_prediction.monitoring.drift import check_dataframe_drift
from disease_prediction.training.mlflow_tracking import resolve_tracking_uri

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionOutput:
    """Structured prediction response for a single patient record."""

    disease_key: str
    display_name: str
    prediction: int
    label: str
    probability: float
    threshold: float
    risk_level: str
    model_name: str
    drift_warnings: list[str]
    top_features: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction output to a plain dictionary."""
        return asdict(self)


def _classify_risk(probability: float, threshold: float) -> str:
    if probability < 0.35:
        return "Low"
    high_cutoff = max(threshold, 0.65)
    if probability < high_cutoff:
        return "Moderate"
    return "High"


class DiseasePredictor:
    """Loads a registered disease pipeline + metadata and serves DataFrame predictions.

    Supports both DataFrame-native batch inference (``predict_dataframe``) and
    dictionary convenience helpers (``predict_one``, ``predict_batch``).

    Args:
        disease_key: Key from ``DISEASE_CONFIGS`` (e.g., ``"diabetes"``).
        models_dir: Directory containing registered model subdirectories.

    Raises:
        KeyError: If ``disease_key`` is not a configured disease.
        FileNotFoundError: If ``model.joblib`` or ``metadata.json`` is missing.
        RuntimeError: If the model artifact fails SHA-256 integrity verification.
    """

    def __init__(
        self,
        disease_key: str,
        models_dir: Path = MODELS_DIR,
        use_mlflow_registry: bool | None = None,
        mlflow_alias: str | None = None,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self.disease_key = disease_key
        self.config: DiseaseConfig = get_disease_config(disease_key)
        self.model_dir = models_dir / disease_key

        model_path = self.model_dir / "model.joblib"
        metadata_path = self.model_dir / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Trained metadata not found for '{disease_key}' in {self.model_dir}. "
                "Run `disease-ml train` first."
            )

        self.metadata: dict[str, Any] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        registry_enabled = (
            use_mlflow_registry
            if use_mlflow_registry is not None
            else os.environ.get("DISEASE_ML_USE_MLFLOW_REGISTRY", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        alias = mlflow_alias or os.environ.get("DISEASE_ML_MLFLOW_ALIAS", "champion").strip()

        if registry_enabled:
            loaded = self._try_load_from_mlflow(
                disease_key=disease_key,
                alias=alias,
                tracking_uri=mlflow_tracking_uri,
                artifacts_dir=models_dir.parent,
            )
            if loaded is not None:
                self.model = loaded
                self.model_source = f"mlflow:models:/disease_{disease_key}@{alias}"
                return

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained artifacts not found for '{disease_key}' in {self.model_dir}. "
                "Run `disease-ml train` first."
            )

        expected_sha = self.metadata.get("model_sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Model artifact integrity check failed for '{disease_key}': "
                    f"expected SHA-256 {expected_sha}, got {actual_sha}."
                )

        self.model = joblib.load(model_path)
        self.model_source = f"joblib:{model_path}"

    @staticmethod
    def _try_load_from_mlflow(
        *,
        disease_key: str,
        alias: str,
        tracking_uri: str | None,
        artifacts_dir: Path,
    ) -> Any | None:
        """Attempt to load a registered model alias from MLflow, returning None on failure."""
        model_uri = f"models:/disease_{disease_key}@{alias}"
        try:
            import mlflow
            import mlflow.sklearn

            resolved_uri = resolve_tracking_uri(
                tracking_uri=tracking_uri,
                artifacts_dir=artifacts_dir,
            )
            mlflow.set_tracking_uri(resolved_uri)
            model = mlflow.sklearn.load_model(model_uri)
            logger.info("[%s] Loaded model from MLflow Registry: %s", disease_key, model_uri)
            return model
        except Exception as exc:
            logger.warning(
                "[%s] Could not load %s from MLflow Registry (%s); falling back to model.joblib.",
                disease_key,
                model_uri,
                exc,
            )
            return None

    def prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate, type-coerce, and align an input DataFrame to the model schema.

        Args:
            df: Input DataFrame containing all required columns in ``config.feature_names``.

        Returns:
            Cleaned ``pandas.DataFrame`` with columns ordered per ``config.feature_names``,
            numeric types coerced, and domain zero-as-NaN values normalized.

        Raises:
            ValueError: If ``df`` is empty, missing required columns, or contains non-numeric
                values in numeric columns.
        """
        if df.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        normalized = df.copy()
        normalized.columns = [str(c).strip() for c in normalized.columns]

        expected = self.config.feature_names
        missing = [f for f in expected if f not in normalized.columns]
        if missing:
            raise ValueError(
                f"Input is missing required features for '{self.disease_key}': {missing}"
            )

        aligned = normalized[expected].copy()
        for spec in self.config.features:
            col = aligned[spec.name]
            if spec.dtype == "category":
                aligned[spec.name] = col.apply(
                    lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else str(v).strip()
                )
            else:
                coerced_vals: list[float] = []
                for val in col.tolist():
                    if pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
                        coerced_vals.append(float("nan"))
                        continue
                    try:
                        num = float(val)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Feature '{spec.name}' must be numeric, got {val!r}."
                        ) from exc
                    if spec.name in self.config.zero_as_nan_columns and num == 0.0:
                        coerced_vals.append(float("nan"))
                    else:
                        coerced_vals.append(num)
                aligned[spec.name] = coerced_vals

        return aligned

    def predict_dataframe(self, df: pd.DataFrame) -> list[PredictionOutput]:
        """Run schema-validated, drift-monitored predictions on a ``pandas.DataFrame``.

        Args:
            df: Input DataFrame containing at least the required feature columns.

        Returns:
            List of ``PredictionOutput`` objects aligned row-by-row with ``df``.
        """
        prepared_df = self.prepare_dataframe(df)
        probs = self.model.predict_proba(prepared_df)[:, 1]

        threshold = float(self.metadata.get("optimal_threshold", 0.5))
        ref_stats = self.metadata.get("reference_stats", {})
        top_feats = self.metadata.get("feature_importance", [])[:5]
        model_name = str(self.metadata.get("best_model_name", "unknown"))

        raw_records = df[self.config.feature_names].to_dict(orient="records")
        drift_per_row = check_dataframe_drift(prepared_df, ref_stats)

        outputs: list[PredictionOutput] = []
        for idx, (rec, prob, warnings) in enumerate(
            zip(raw_records, probs, drift_per_row, strict=True)
        ):
            prob_f = round(float(prob), 4)
            pred = int(prob_f >= threshold)
            label = (
                self.config.positive_label
                if pred == 1
                else self.config.negative_label
            )

            # Compute model-agnostic local feature impact vs. training median baseline
            row_df = prepared_df.iloc[[idx]]
            enriched_features: list[dict[str, Any]] = []
            for f in top_feats:
                fname = f["feature"]
                ref = ref_stats.get(fname, {})
                baseline = ref.get("q50")
                if baseline is None and ref.get("categories"):
                    baseline = ref["categories"][0]

                local_impact = 0.0
                if baseline is not None:
                    perturbed = row_df.copy()
                    perturbed[fname] = baseline
                    base_prob = float(self.model.predict_proba(perturbed)[0, 1])
                    local_impact = round(float(prob) - base_prob, 4)

                enriched_features.append(
                    {
                        "feature": fname,
                        "importance": f["importance_mean"],
                        "value": rec.get(fname),
                        "local_impact": local_impact,
                    }
                )

            outputs.append(
                PredictionOutput(
                    disease_key=self.disease_key,
                    display_name=self.config.display_name,
                    prediction=pred,
                    label=label,
                    probability=prob_f,
                    threshold=threshold,
                    risk_level=_classify_risk(prob_f, threshold),
                    model_name=model_name,
                    drift_warnings=warnings,
                    top_features=enriched_features,
                )
            )
        return outputs

    def predict_batch(self, records: list[dict[str, Any]]) -> list[PredictionOutput]:
        """Run validated, drift-monitored predictions on a list of feature dictionaries.

        Args:
            records: Non-empty list of patient feature dictionaries.

        Returns:
            List of ``PredictionOutput`` objects aligned with ``records``.

        Raises:
            ValueError: If ``records`` is empty or fails schema validation.
        """
        if not records:
            raise ValueError("Input records list cannot be empty.")
        return self.predict_dataframe(pd.DataFrame(records))

    def predict_one(self, record: dict[str, Any]) -> PredictionOutput:
        """Run prediction on a single patient feature dictionary.

        Args:
            record: Dictionary mapping feature names to clinical values.

        Returns:
            A single ``PredictionOutput`` instance.
        """
        return self.predict_batch([record])[0]


@lru_cache(maxsize=16)
def get_predictor(disease_key: str, models_dir: str = str(MODELS_DIR)) -> DiseasePredictor:
    """Return a cached ``DiseasePredictor`` for fast repeated inference in API/UI.

    Args:
        disease_key: Key from ``DISEASE_CONFIGS``.
        models_dir: String path to the registered models directory.

    Returns:
        Cached ``DiseasePredictor`` instance.
    """
    return DiseasePredictor(disease_key=disease_key, models_dir=Path(models_dir))
