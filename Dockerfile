# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# 1. Build the React single-page app
# ---------------------------------------------------------------------------
FROM node:20-alpine AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# 2. Runtime: FastAPI serves the API and the built SPA from one origin
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/data/hf \
    SENTENCE_TRANSFORMERS_HOME=/data/hf \
    DATA_DIR=/data

WORKDIR /app

# libgomp1 is required by PyTorch CPU wheels; curl is used by the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install a CPU-only PyTorch first so the image does not pull multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY backend/requirements-full.txt ./requirements-full.txt
RUN pip install -r requirements-full.txt

COPY backend/ ./
COPY --from=frontend /ui/dist ./app/static

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/api/health" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
