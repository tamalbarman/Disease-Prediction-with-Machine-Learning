# Contributing to MedDetectives

Thank you for your interest in contributing to **MedDetectives**! Whether you are fixing a bug, improving model calibration, refining the React UI, or referencing this project for your own research, contributions are welcome.

## Project Structure

- `src/disease_prediction/` — Modular ML pipeline, drift monitoring, audit logging, CLI, and FastAPI service.
- `web/` — React + Vite + Tailwind CSS frontend (built into `web/dist/` and served automatically by FastAPI at `/`).
- `frontend/` — Lightweight vanilla HTML/CSS/JS fallback UI.
- `data_sets/` — Public clinical CSV datasets used for training.
- `artifacts/` — Trained calibrated pipelines (`model.joblib`), `metadata.json`, `registry.json`, and evaluation reports.
- `tests/` — `pytest` unit and integration tests.

## Quick Local Setup

```bash
# 1. Fork and clone the repository
git clone https://github.com/tamalbarman/Disease-Prediction-with-Machine-Learning.git
cd Disease-Prediction-with-Machine-Learning

# 2. Switch to the development branch
git checkout development

# 3. Install Python dependencies (add [train] for MLflow & plots)
pip install -e ".[dev]"

# 4. Install and build the React UI (optional, requires Node >= 18)
npm --prefix web install
npm --prefix web run build
```

## Running Locally

```bash
# Start FastAPI + Web UI at http://localhost:8000
make serve

# Optional: run React dev server with live reload at http://localhost:5173
npm --prefix web run dev

# Inspect MLflow experiments (requires .[train])
make mlflow-ui
```

## Branch & Pull Request Workflow

1. Create a feature branch from **`development`** (do not open PRs directly against `main` unless requested).
2. Keep changes focused and leak-free (fit imputers, scalers, and encoders strictly inside `scikit-learn` CV folds).
3. Run checks before opening a PR:
   ```bash
   make lint    # ruff check src tests
   make test    # PYTHONPATH=src pytest
   npm --prefix web run build
   ```
4. Open a Pull Request targeting **`development`** with a brief summary of your change and test results.

## Citation & Research Reference

If you reference this project in academic or research work, please cite our published paper:

- **IJCRT Paper (`IJCRT2406719`)**: https://www.ijcrt.org/papers/IJCRT2406719.pdf
- **Institution**: Narula Institute of Technology
- **Authors**: Tamal Barman, Ankita Mitra, Kabita Singh, Ranjit Kumar Yadav

## Disclaimer

This repository is for educational and research purposes only and is **not** intended for clinical diagnosis or medical decision-making.
