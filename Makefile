.PHONY: install train evaluate serve test lint mlflow-ui docker-build clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e ".[dev]"

train:
	PYTHONPATH=src $(PYTHON) -m disease_prediction.cli train

evaluate:
	PYTHONPATH=src $(PYTHON) -m disease_prediction.cli evaluate

serve:
	PYTHONPATH=src $(PYTHON) -m uvicorn disease_prediction.api.app:app --host 0.0.0.0 --port 8000

mlflow-ui:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000

test:
	PYTHONPATH=src pytest

lint:
	ruff check src tests

docker-build:
	docker build -t disease-prediction-ml:latest .

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
