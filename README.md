# MedDetectives — Multi-Disease ML Pipeline

A production-grade machine learning pipeline for predicting **Diabetes**, **Heart Disease**, **Parkinson's Disease**, **Breast Cancer**, and **Lung Cancer** from clinical and biomedical measurements.

Originally built as a college project with standalone Jupyter notebooks and a Streamlit script, this repository has been re-architected into a modular, leak-free, calibrated, and drift-monitored ML system with a FastAPI REST service, bespoke ClinicalML Web UI, SQLite prediction audit log, automated tests, Docker support, and GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    A["CSV Datasets"] --> B["loader.py (Clean & Deduplicate)"]
    B --> C["ColumnTransformer (Median/Mode Impute + RobustScaler + OHE)"]
    C --> D["5-Fold Stratified GridSearchCV (LR, RF, HistGB, SVC, XGBoost)"]
    D --> E["CalibratedClassifierCV + OOF Threshold Tuning"]
    E --> F["artifacts/models/ (.joblib + SHA-256 metadata.json)"]
    F --> G["DiseasePredictor (DataFrame API + Drift + Local Impact)"]
    G --> H["FastAPI (/predict, /model-card, /metrics, /monitoring/audit)"]
    H --> I["React + Vite + Tailwind Studio (web/) & PDF Report"]
```

## Highlights & Tech Stack

- **ML & Backend**: Python 3.10+, `scikit-learn`, `XGBoost`, `pandas`, `NumPy`, `joblib`, `Pydantic`, `FastAPI`, `Uvicorn`, `MLflow` (optional `[train]` extra), SQLite audit log.
- **Frontend (`web/`)**: **React 18**, **Vite 6**, **Tailwind CSS v4**, **Lucide Icons**, **jsPDF** — featuring a Landing Page, system-default Dark/Light mode, interactive **What-If Risk Simulator**, **Batch CSV Screening** (up to 500 records), downloadable **PDF Screening Reports**, and **Model Card Explorer**. (`frontend/` remains as a lightweight vanilla HTML/CSS/JS fallback.)
- **MLOps & CI/CD**: GitHub Actions (`ruff`, `pytest`, multi-stage `Dockerfile` build with `node:22-slim` + `python:3.12-slim`) and **Render** auto-deploy from `main`.
- **Open-Source Ready**: MIT [LICENSE](LICENSE), [CONTRIBUTING.md](CONTRIBUTING.md), and published **IJCRT** research paper ([IJCRT2406719](https://www.ijcrt.org/papers/IJCRT2406719.pdf)).

## Before vs. After (Learning Showcase)

| Area | Original College Project | Production ML Pipeline |
| :--- | :--- | :--- |
| **Data Leakage** | `StandardScaler` fit before split; 723 duplicate rows in `heart.csv` | `ColumnTransformer` fit strictly inside CV folds; pre-split deduplication |
| **Feature Bugs** | `id` kept in Breast Cancer; `GENDER` omitted at inference in Lung Cancer | Typed `FeatureSpec` schemas shared across training, API, and UI |
| **Model Selection** | Single untuned `SVC` / `LogisticRegression` | 5-model `StratifiedKFold` `GridSearchCV` + `CalibratedClassifierCV` |
| **Serialization** | Legacy `.sav` pickle with hardcoded `C:\Users\...` paths | Compressed `.joblib` + `SHA-256` integrity verification |
| **Observability** | None | Drift warnings, per-patient local impact, `/metrics`, SQLite audit log |

## Key Modern ML Enhancements

- **Leak-Free `scikit-learn` Pipelines**: `ColumnTransformer` + `Pipeline` with `SimpleImputer(median/most_frequent)`, `RobustScaler`, and `OneHotEncoder(handle_unknown="ignore")` fitted strictly inside cross-validation folds.
- **Data Quality & Deduplication**: Automated column normalization, ID/unnamed column removal, domain-aware zero-to-NaN handling (for Pima Diabetes clinical measurements), and pre-split deduplication (e.g., removing 723 duplicate rows in `heart.csv` and 33 in `lung cancer.csv` to prevent train-test leakage).
- **Automated Model Selection**: Compares **Logistic Regression**, **Random Forest**, **HistGradientBoosting**, **RBF SVC**, and **XGBoost** via `StratifiedKFold` `GridSearchCV` optimizing `roc_auc`.
- **Probability Calibration & Threshold Tuning**: Wraps winning pipelines in `CalibratedClassifierCV` (`isotonic` or `sigmoid`) and selects F1-optimal decision thresholds on out-of-fold predictions.
- **Explainability & Drift Monitoring**: Computes model-agnostic **Permutation Feature Importance** on held-out test sets and profiles training distributions to flag out-of-range or extreme z-score inputs at inference time.
- **Production Serving**: Versioned `.joblib` + JSON metadata registry with SHA-256 verification, **FastAPI** REST API with Pydantic validation, bespoke **ClinicalML Web UI** served at `/`, **Docker**, and **GitHub Actions** CI.

## Model Benchmarks (Held-Out Test Set)

| Disease | Winning Model | Calibration | Threshold | ROC-AUC | PR-AUC | F1 Score | Brier Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Diabetes** | `logistic_regression` | `isotonic` | 0.56 | 0.8143 | 0.6692 | 0.5474 | 0.1754 |
| **Heart Disease** | `svc_rbf` | `sigmoid` | 0.39 | 0.8658 | 0.8794 | 0.7879 | 0.1501 |
| **Parkinson's** | `hist_gradient_boosting` | `sigmoid` | 0.75 | 0.9690 | 0.9906 | 0.9259 | 0.0651 |
| **Breast Cancer** | `logistic_regression` | `isotonic` | 0.52 | 0.9980 | 0.9970 | 0.9880 | 0.0130 |
| **Lung Cancer** | `logistic_regression` | `sigmoid` | 0.34 | 0.9688 | 0.9951 | 0.9400 | 0.0572 |

## Project Structure

```text
├── web/                          # React + Vite + Tailwind CSS Studio (built into web/dist)
├── frontend/                     # Fallback vanilla HTML/CSS/JS UI
├── artifacts/
│   ├── models/<disease>/         # Registered calibrated pipelines (model.joblib + metadata.json)
│   └── reports/                  # Per-disease evaluation & benchmark_summary.json
├── data_sets/                    # Raw CSV datasets for all 5 diseases
├── src/disease_prediction/
│   ├── api/app.py                # FastAPI REST inference service
│   ├── data/loader.py            # Dataset loading, normalization, deduplication, validation
│   ├── inference/predictor.py    # Schema-validated, drift-aware prediction service
│   ├── monitoring/drift.py       # Training distribution profiling & inference drift checks
│   ├── pipelines/builder.py      # ColumnTransformer & candidate model definitions
│   ├── training/trainer.py       # Stratified CV, tuning, calibration, threshold & importance
│   ├── training/mlflow_tracking.py # MLflow experiment tracking, plots & model registry
│   ├── cli.py                    # CLI entrypoint (`train`, `evaluate`, `predict`)
│   └── config.py                 # Typed disease configs & clinical feature schemas
├── tests/                        # Unit & integration tests (pytest)
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff + pytest)
├── Dockerfile                    # Container image for FastAPI serving
└── pyproject.toml                # Package metadata, dependencies, ruff & pytest config
```

## How Data Is Collected, Processed & Stored

1. **Raw Datasets (`data_sets/`)**:
   - Clinical and biomedical CSV files for all 5 diseases (`diabetes dataset.csv`, `heart.csv`, `parkinsons.csv`, `breast_cancer.csv`, `lung cancer.csv`) are stored under `data_sets/`.
   - New or updated CSVs can be dropped into `data_sets/` as long as they match the `FeatureSpec` schema in `src/disease_prediction/config.py`.
2. **Ingestion & Cleaning (`src/disease_prediction/data/loader.py`)**:
   - Normalizes column names (e.g., strips trailing spaces), removes ID/unnamed columns (`id`, `Unnamed: 32`, `name`), deduplicates rows *before* splitting to prevent train-test leakage, and converts domain-impossible zeros (e.g., `Glucose=0`) to `NaN` for median imputation.
3. **Inference Audit Storage (`artifacts/audit_log.sqlite3`)**:
   - Every `/predict/{disease_key}` API call logs anonymized input features, calibrated probability, risk tier, and drift warning count to `artifacts/audit_log.sqlite3` (queryable at `GET /monitoring/audit`).

## How Models Are Trained & Stored

1. **Trigger Training**:
   ```bash
   make train
   # or: PYTHONPATH=src python3 -m disease_prediction.cli train
   ```
2. **Training Pipeline (`src/disease_prediction/training/trainer.py`)**:
   - **80/20 Stratified Split** (`train_test_split(..., stratify=y, random_state=42)`).
   - **5-Fold Stratified CV (`GridSearchCV`)**: Evaluates `logistic_regression`, `random_forest`, `hist_gradient_boosting`, `svc_rbf`, and `xgboost` with `ColumnTransformer` (`SimpleImputer` + `RobustScaler` + `OneHotEncoder`) fitted strictly inside each fold.
   - **Calibration & Thresholding**: Wraps the best pipeline in `CalibratedClassifierCV` (`isotonic` or `sigmoid`) and selects the F1-optimal threshold on out-of-fold probabilities.
   - **Evaluation**: Computes Train vs. Test Set metrics, `generalization_gap`, `permutation_importance`, and training reference distribution stats.
3. **Artifact Storage (`artifacts/`)**:
   - `artifacts/models/<disease>/model.joblib` — Compressed (`compress=3`) calibrated pipeline.
   - `artifacts/models/<disease>/metadata.json` — Feature schema, optimal threshold, `model_sha256`, `model_size_bytes`, `sklearn_version`, reference drift stats, and Train/Test metrics.
   - `artifacts/registry.json` — Central manifest indexing all 5 registered models.
   - `artifacts/reports/*.json` — Per-disease evaluation reports and `benchmark_summary.json`.

## Quickstart

### One-Click Launch

- **Windows**: Double-click `run_meddetectives.bat` (auto-trains if needed, opens `http://localhost:8000`, and starts the server).
- **Linux / macOS**: Run `./run_meddetectives.sh`.

### Manual Setup in Your Active Environment

Activate your Python environment (e.g. `activate-ai`) and install the package:

```bash
pip install -e ".[dev]"
```

### 2. Train & Evaluate All Models

```bash
PYTHONPATH=src python -m disease_prediction.cli train
PYTHONPATH=src python -m disease_prediction.cli evaluate
```

### 3. Run the Web UI & FastAPI Service

```bash
make serve
```

- **ClinicalML Web UI**: `http://localhost:8000`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`

### 4. Inspect Experiments in MLflow UI

```bash
make mlflow-ui
```

- **MLflow Tracking UI**: `http://localhost:5000` (backed by `sqlite:///artifacts/mlflow.db`)
- Disable tracking for quick local runs with `--no-mlflow` or `DISEASE_ML_ENABLE_MLFLOW=false`.

### 6. Run Linting & Tests

```bash
make lint
make test
```

*(Optional: build the React UI locally with `npm --prefix web install && npm --prefix web run build`.)*

## Research Paper & Institution

Developed as a **Final Year Project** at **Narula Institute of Technology** and published in the International Journal of Creative Research Thoughts (IJCRT):

- **Paper PDF**: [IJCRT2406719 — Disease Prediction with Machine Learning](https://www.ijcrt.org/papers/IJCRT2406719.pdf)

## Developers

- [**Tamal Barman**](https://www.linkedin.com/in/tammalbarman/) | [**Ankita Mitra**](https://www.linkedin.com/in/ankitaamitra/) | [**Kabita Singh**](https://www.linkedin.com/in/kabita-singh-30a747200/) | [**Ranjit Kumar Yadav**](https://www.linkedin.com/in/ranjit-kumar-yadav-3b2a21200/)

## Contributing & License

Contributions and research references are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [LICENSE](LICENSE).

> **Disclaimer**: MedDetectives is an educational and research screening tool only. It is **not** a medical diagnosis and does not replace consultation with a qualified clinician.
