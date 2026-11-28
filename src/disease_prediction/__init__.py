"""Production-grade Multi-Disease Prediction ML Pipeline.

Public API exports for data loading, training, and DataFrame-native inference:

    >>> from disease_prediction import DiseasePredictor, load_and_validate_dataset, train_disease_model
"""

from disease_prediction.config import (
    DISEASE_CONFIGS,
    DiseaseConfig,
    FeatureSpec,
    get_disease_config,
)
from disease_prediction.data.loader import DatasetSummary, load_and_validate_dataset
from disease_prediction.inference.predictor import DiseasePredictor, PredictionOutput, get_predictor
from disease_prediction.training.trainer import (
    TrainingResult,
    train_all_models,
    train_disease_model,
)

__version__ = "2.0.0"

__all__ = [
    "DISEASE_CONFIGS",
    "DatasetSummary",
    "DiseaseConfig",
    "DiseasePredictor",
    "FeatureSpec",
    "PredictionOutput",
    "TrainingResult",
    "__version__",
    "get_disease_config",
    "get_predictor",
    "load_and_validate_dataset",
    "train_all_models",
    "train_disease_model",
]
