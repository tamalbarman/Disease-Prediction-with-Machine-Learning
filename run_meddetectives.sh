#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)/src"

echo "=================================================="
echo "  MedDetectives - Production ML Pipeline Launcher"
echo "=================================================="

if [ ! -f "artifacts/registry.json" ]; then
  echo "[INFO] No trained model registry found. Training all 5 disease models..."
  python3 -m disease_prediction.cli train
fi

echo "[INFO] Starting MedDetectives Web UI & FastAPI server on http://localhost:8000 ..."
if command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://localhost:8000" >/dev/null 2>&1) &
elif command -v open >/dev/null 2>&1; then
  (sleep 2 && open "http://localhost:8000" >/dev/null 2>&1) &
fi

python3 -m uvicorn disease_prediction.api.app:app --host 0.0.0.0 --port 8000
