@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   MedDetectives - Production ML Pipeline Launcher
echo ==================================================

set "PYTHONPATH=%~dp0src"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH. Activate your virtual environment first.
    pause
    exit /b 1
)

if not exist "artifacts\registry.json" (
    echo [INFO] No trained model registry found. Training all 5 disease models...
    python -m disease_prediction.cli train
    if errorlevel 1 (
        echo [ERROR] Model training failed.
        pause
        exit /b 1
    )
)

echo [INFO] Starting MedDetectives Web UI and FastAPI server on http://localhost:8000 ...
start "" http://localhost:8000
python -m uvicorn disease_prediction.api.app:app --host 0.0.0.0 --port 8000

endlocal
