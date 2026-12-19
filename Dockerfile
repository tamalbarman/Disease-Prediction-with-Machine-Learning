FROM node:22-slim AS web-builder
WORKDIR /web
COPY web/package*.json ./
RUN npm install --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LOG_FORMAT=json

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY --from=web-builder /web/dist ./web/dist
COPY data_sets/ ./data_sets/
COPY artifacts/ ./artifacts/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "disease_prediction.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
