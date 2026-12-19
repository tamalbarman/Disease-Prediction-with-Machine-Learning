"""Central configuration and clinical feature schemas for all disease tasks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(
    os.environ.get("DISEASE_ML_ROOT", Path(__file__).resolve().parents[2])
).resolve()
DATA_DIR = PROJECT_ROOT / "data_sets"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


@dataclass(frozen=True)
class FeatureSpec:
    """Schema and clinical metadata for a single input feature."""

    name: str
    label: str
    dtype: Literal["float", "int", "category"] = "float"
    description: str = ""
    min_val: float | None = None
    max_val: float | None = None
    default: float | int | str | None = None
    choices: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DiseaseConfig:
    """End-to-end configuration for a disease prediction task."""

    key: str
    display_name: str
    dataset_file: str
    target_column: str
    positive_label: str
    negative_label: str
    features: tuple[FeatureSpec, ...]
    target_mapping: dict[str, int] | None = None
    drop_columns: tuple[str, ...] = ()
    deduplicate: bool = True
    zero_as_nan_columns: tuple[str, ...] = ()
    group_column: str | None = None
    group_regex: str | None = None
    threshold_metric: Literal["f1", "f2", "youden"] = "f1"
    description: str = ""
    extra_metadata: dict[str, str] = field(default_factory=dict)

    @property
    def dataset_path(self) -> Path:
        return DATA_DIR / self.dataset_file

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric_features(self) -> list[str]:
        return [f.name for f in self.features if f.dtype in ("float", "int")]

    @property
    def categorical_features(self) -> list[str]:
        return [f.name for f in self.features if f.dtype == "category"]


DISEASE_CONFIGS: dict[str, DiseaseConfig] = {
    "diabetes": DiseaseConfig(
        key="diabetes",
        display_name="Diabetes Prediction",
        dataset_file="diabetes dataset.csv",
        target_column="Outcome",
        positive_label="Diabetes Positive",
        negative_label="No Diabetes",
        deduplicate=True,
        zero_as_nan_columns=("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"),
        threshold_metric="f2",
        description="Pima Indians Diabetes clinical diagnostic dataset.",
        features=(
            FeatureSpec("Pregnancies", "Pregnancies", "int", "Number of pregnancies", 0, 20, 1),
            FeatureSpec("Glucose", "Glucose Level (mg/dL)", "float", "Plasma glucose concentration", 40, 250, 117.0),
            FeatureSpec("BloodPressure", "Blood Pressure (mm Hg)", "float", "Diastolic blood pressure", 20, 140, 72.0),
            FeatureSpec("SkinThickness", "Skin Thickness (mm)", "float", "Triceps skin fold thickness", 5, 100, 23.0),
            FeatureSpec("Insulin", "Insulin Level (mu U/ml)", "float", "2-Hour serum insulin", 10, 900, 30.5),
            FeatureSpec("BMI", "BMI (kg/m²)", "float", "Body mass index", 10.0, 70.0, 32.0),
            FeatureSpec(
                "DiabetesPedigreeFunction",
                "Diabetes Pedigree Function",
                "float",
                "Genetic predisposition score",
                0.05,
                2.5,
                0.37,
            ),
            FeatureSpec("Age", "Age (years)", "int", "Patient age in years", 18, 100, 29),
        ),
    ),
    "heart_disease": DiseaseConfig(
        key="heart_disease",
        display_name="Heart Disease Prediction",
        dataset_file="heart.csv",
        target_column="target",
        positive_label="Heart Disease Detected",
        negative_label="Healthy Heart",
        deduplicate=True,
        description="Cleveland / UCI Heart Disease clinical dataset.",
        features=(
            FeatureSpec("age", "Age (years)", "int", "Patient age in years", 20, 100, 54),
            FeatureSpec("sex", "Sex (1=Male, 0=Female)", "int", "Biological sex (1=Male, 0=Female)", 0, 1, 1),
            FeatureSpec("cp", "Chest Pain Type (0-3)", "int", "Chest pain type (0: typical, 1: atypical, 2: non-anginal, 3: asymptomatic)", 0, 3, 1),
            FeatureSpec("trestbps", "Resting Blood Pressure (mm Hg)", "float", "Resting blood pressure on admission", 80, 220, 130.0),
            FeatureSpec("chol", "Serum Cholesterol (mg/dL)", "float", "Serum cholesterol", 100, 600, 240.0),
            FeatureSpec("fbs", "Fasting Blood Sugar > 120 mg/dL (1=Yes, 0=No)", "int", "Fasting blood sugar > 120 mg/dL", 0, 1, 0),
            FeatureSpec("restecg", "Resting ECG (0-2)", "int", "Resting electrocardiographic results", 0, 2, 1),
            FeatureSpec("thalach", "Max Heart Rate Achieved", "float", "Maximum heart rate achieved", 60, 220, 150.0),
            FeatureSpec("exang", "Exercise Induced Angina (1=Yes, 0=No)", "int", "Exercise induced angina", 0, 1, 0),
            FeatureSpec("oldpeak", "ST Depression (oldpeak)", "float", "ST depression induced by exercise relative to rest", 0.0, 7.0, 1.0),
            FeatureSpec("slope", "ST Slope (0-2)", "int", "Slope of the peak exercise ST segment", 0, 2, 1),
            FeatureSpec("ca", "Major Vessels Colored (0-4)", "int", "Number of major vessels colored by fluoroscopy", 0, 4, 0),
            FeatureSpec("thal", "Thalassemia (0-3)", "int", "Thalassemia status (1=normal, 2=fixed defect, 3=reversible defect)", 0, 3, 2),
        ),
    ),
    "parkinsons": DiseaseConfig(
        key="parkinsons",
        display_name="Parkinson's Disease Prediction",
        dataset_file="parkinsons.csv",
        target_column="status",
        positive_label="Parkinson's Detected",
        negative_label="Healthy",
        drop_columns=("name",),
        group_column="name",
        group_regex=r"^(.*)_[^_]+$",
        deduplicate=True,
        description="Oxford Parkinson's Disease Detection biomedical voice measurements.",
        features=(
            FeatureSpec("MDVP:Fo(Hz)", "MDVP:Fo(Hz)", "float", "Average vocal fundamental frequency", 80.0, 280.0, 154.0),
            FeatureSpec("MDVP:Fhi(Hz)", "MDVP:Fhi(Hz)", "float", "Maximum vocal fundamental frequency", 90.0, 600.0, 197.0),
            FeatureSpec("MDVP:Flo(Hz)", "MDVP:Flo(Hz)", "float", "Minimum vocal fundamental frequency", 60.0, 250.0, 116.0),
            FeatureSpec("MDVP:Jitter(%)", "MDVP:Jitter(%)", "float", "Variation in fundamental frequency (%)", 0.0, 0.05, 0.005),
            FeatureSpec("MDVP:Jitter(Abs)", "MDVP:Jitter(Abs)", "float", "Absolute jitter in microseconds", 0.0, 0.001, 0.00004),
            FeatureSpec("MDVP:RAP", "MDVP:RAP", "float", "Relative amplitude perturbation", 0.0, 0.03, 0.003),
            FeatureSpec("MDVP:PPQ", "MDVP:PPQ", "float", "Five-point period perturbation quotient", 0.0, 0.03, 0.003),
            FeatureSpec("Jitter:DDP", "Jitter:DDP", "float", "Average absolute difference of differences between cycles", 0.0, 0.1, 0.009),
            FeatureSpec("MDVP:Shimmer", "MDVP:Shimmer", "float", "Variation in amplitude", 0.0, 0.15, 0.025),
            FeatureSpec("MDVP:Shimmer(dB)", "MDVP:Shimmer(dB)", "float", "Variation in amplitude in decibels", 0.0, 1.5, 0.25),
            FeatureSpec("Shimmer:APQ3", "Shimmer:APQ3", "float", "Three-point amplitude perturbation quotient", 0.0, 0.1, 0.013),
            FeatureSpec("Shimmer:APQ5", "Shimmer:APQ5", "float", "Five-point amplitude perturbation quotient", 0.0, 0.1, 0.015),
            FeatureSpec("MDVP:APQ", "MDVP:APQ", "float", "11-point amplitude perturbation quotient", 0.0, 0.15, 0.02),
            FeatureSpec("Shimmer:DDA", "Shimmer:DDA", "float", "Average absolute differences between consecutive amplitudes", 0.0, 0.2, 0.04),
            FeatureSpec("NHR", "NHR", "float", "Noise-to-harmonics ratio", 0.0, 0.35, 0.02),
            FeatureSpec("HNR", "HNR", "float", "Harmonics-to-noise ratio", 5.0, 40.0, 22.0),
            FeatureSpec("RPDE", "RPDE", "float", "Recurrence period density entropy", 0.2, 0.8, 0.5),
            FeatureSpec("DFA", "DFA", "float", "Detrended fluctuation analysis", 0.5, 0.9, 0.72),
            FeatureSpec("spread1", "spread1", "float", "Nonlinear measure of fundamental frequency variation 1", -9.0, -2.0, -5.7),
            FeatureSpec("spread2", "spread2", "float", "Nonlinear measure of fundamental frequency variation 2", 0.0, 0.5, 0.22),
            FeatureSpec("D2", "D2", "float", "Correlation dimension", 1.0, 4.0, 2.38),
            FeatureSpec("PPE", "PPE", "float", "Pitch period entropy", 0.0, 0.6, 0.2),
        ),
    ),
    "breast_cancer": DiseaseConfig(
        key="breast_cancer",
        display_name="Breast Cancer Classification",
        dataset_file="breast_cancer.csv",
        target_column="diagnosis",
        target_mapping={"M": 1, "B": 0},
        positive_label="Malignant",
        negative_label="Benign",
        drop_columns=("id", "Unnamed: 32"),
        deduplicate=True,
        description="Wisconsin Diagnostic Breast Cancer (WDBC) cell nuclei dataset.",
        features=(
            FeatureSpec("radius_mean", "Radius Mean", "float", "Mean distance from center to perimeter", 5.0, 35.0, 14.0),
            FeatureSpec("texture_mean", "Texture Mean", "float", "Standard deviation of gray-scale values", 5.0, 45.0, 19.0),
            FeatureSpec("perimeter_mean", "Perimeter Mean", "float", "Mean size of the core tumor", 40.0, 200.0, 92.0),
            FeatureSpec("area_mean", "Area Mean", "float", "Mean area of the core tumor", 100.0, 2600.0, 650.0),
            FeatureSpec("smoothness_mean", "Smoothness Mean", "float", "Local variation in radius lengths", 0.04, 0.2, 0.096),
            FeatureSpec("compactness_mean", "Compactness Mean", "float", "Perimeter² / area - 1.0", 0.01, 0.4, 0.104),
            FeatureSpec("concavity_mean", "Concavity Mean", "float", "Severity of concave portions of contour", 0.0, 0.5, 0.088),
            FeatureSpec("concave points_mean", "Concave Points Mean", "float", "Number of concave portions of contour", 0.0, 0.25, 0.048),
            FeatureSpec("symmetry_mean", "Symmetry Mean", "float", "Symmetry of cell nuclei", 0.1, 0.35, 0.18),
            FeatureSpec("fractal_dimension_mean", "Fractal Dimension Mean", "float", "Coastline approximation - 1", 0.04, 0.12, 0.062),
            FeatureSpec("radius_se", "Radius SE", "float", "Standard error of radius", 0.05, 3.5, 0.4),
            FeatureSpec("texture_se", "Texture SE", "float", "Standard error of texture", 0.2, 5.5, 1.2),
            FeatureSpec("perimeter_se", "Perimeter SE", "float", "Standard error of perimeter", 0.5, 25.0, 2.8),
            FeatureSpec("area_se", "Area SE", "float", "Standard error of area", 5.0, 600.0, 40.0),
            FeatureSpec("smoothness_se", "Smoothness SE", "float", "Standard error of smoothness", 0.001, 0.04, 0.007),
            FeatureSpec("compactness_se", "Compactness SE", "float", "Standard error of compactness", 0.001, 0.15, 0.025),
            FeatureSpec("concavity_se", "Concavity SE", "float", "Standard error of concavity", 0.0, 0.45, 0.03),
            FeatureSpec("concave points_se", "Concave Points SE", "float", "Standard error of concave points", 0.0, 0.06, 0.012),
            FeatureSpec("symmetry_se", "Symmetry SE", "float", "Standard error of symmetry", 0.005, 0.1, 0.02),
            FeatureSpec("fractal_dimension_se", "Fractal Dimension SE", "float", "Standard error of fractal dimension", 0.0005, 0.04, 0.0038),
            FeatureSpec("radius_worst", "Radius Worst", "float", "Worst (largest) radius", 7.0, 40.0, 16.0),
            FeatureSpec("texture_worst", "Texture Worst", "float", "Worst texture", 10.0, 55.0, 25.0),
            FeatureSpec("perimeter_worst", "Perimeter Worst", "float", "Worst perimeter", 45.0, 260.0, 107.0),
            FeatureSpec("area_worst", "Area Worst", "float", "Worst area", 150.0, 4500.0, 880.0),
            FeatureSpec("smoothness_worst", "Smoothness Worst", "float", "Worst smoothness", 0.05, 0.25, 0.13),
            FeatureSpec("compactness_worst", "Compactness Worst", "float", "Worst compactness", 0.02, 1.2, 0.25),
            FeatureSpec("concavity_worst", "Concavity Worst", "float", "Worst concavity", 0.0, 1.3, 0.27),
            FeatureSpec("concave points_worst", "Concave Points Worst", "float", "Worst concave points", 0.0, 0.35, 0.11),
            FeatureSpec("symmetry_worst", "Symmetry Worst", "float", "Worst symmetry", 0.1, 0.7, 0.29),
            FeatureSpec("fractal_dimension_worst", "Fractal Dimension Worst", "float", "Worst fractal dimension", 0.05, 0.25, 0.084),
        ),
    ),
    "lung_cancer": DiseaseConfig(
        key="lung_cancer",
        display_name="Lung Cancer Prediction",
        dataset_file="lung cancer.csv",
        target_column="LUNG_CANCER",
        target_mapping={"YES": 1, "NO": 0},
        positive_label="Lung Cancer Risk",
        negative_label="Low Lung Cancer Risk",
        deduplicate=True,
        threshold_metric="youden",
        description="Lung cancer survey & clinical symptom dataset (1=No, 2=Yes for binary symptoms).",
        features=(
            FeatureSpec("GENDER", "Gender", "category", "Patient gender (M or F)", default="M", choices=("M", "F")),
            FeatureSpec("AGE", "Age (years)", "int", "Patient age in years", 18, 100, 62),
            FeatureSpec("SMOKING", "Smoking (1=No, 2=Yes)", "int", "Smoking history", 1, 2, 2),
            FeatureSpec("YELLOW_FINGERS", "Yellow Fingers (1=No, 2=Yes)", "int", "Yellow fingers symptom", 1, 2, 2),
            FeatureSpec("ANXIETY", "Anxiety (1=No, 2=Yes)", "int", "Anxiety symptom", 1, 2, 1),
            FeatureSpec("PEER_PRESSURE", "Peer Pressure (1=No, 2=Yes)", "int", "Peer pressure factor", 1, 2, 1),
            FeatureSpec("CHRONIC DISEASE", "Chronic Disease (1=No, 2=Yes)", "int", "History of chronic disease", 1, 2, 1),
            FeatureSpec("FATIGUE", "Fatigue (1=No, 2=Yes)", "int", "Fatigue symptom", 1, 2, 2),
            FeatureSpec("ALLERGY", "Allergy (1=No, 2=Yes)", "int", "Allergy history", 1, 2, 1),
            FeatureSpec("WHEEZING", "Wheezing (1=No, 2=Yes)", "int", "Wheezing symptom", 1, 2, 2),
            FeatureSpec("ALCOHOL CONSUMING", "Alcohol Consuming (1=No, 2=Yes)", "int", "Alcohol consumption", 1, 2, 1),
            FeatureSpec("COUGHING", "Coughing (1=No, 2=Yes)", "int", "Persistent coughing", 1, 2, 2),
            FeatureSpec("SHORTNESS OF BREATH", "Shortness of Breath (1=No, 2=Yes)", "int", "Shortness of breath", 1, 2, 2),
            FeatureSpec("SWALLOWING DIFFICULTY", "Swallowing Difficulty (1=No, 2=Yes)", "int", "Difficulty swallowing", 1, 2, 1),
            FeatureSpec("CHEST PAIN", "Chest Pain (1=No, 2=Yes)", "int", "Chest pain symptom", 1, 2, 2),
        ),
    ),
}


def get_disease_config(disease_key: str) -> DiseaseConfig:
    """Return DiseaseConfig for a given key, raising KeyError with helpful options if missing."""
    if disease_key not in DISEASE_CONFIGS:
        available = ", ".join(sorted(DISEASE_CONFIGS))
        raise KeyError(f"Unknown disease '{disease_key}'. Available: {available}")
    return DISEASE_CONFIGS[disease_key]
