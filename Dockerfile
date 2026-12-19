# ---- frontend build ---------------------------------------------------------
FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- serving image: API (onnxruntime, no PyTorch) -----------------------------
FROM python:3.11-slim AS serve
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements/serve.txt requirements/serve.txt
RUN pip install -r requirements/serve.txt
COPY wearabout/ wearabout/
COPY scripts/ scripts/
COPY models/detector/ models/detector/
COPY --from=ui /ui/dist frontend/dist
RUN useradd -m -u 1000 app && mkdir -p /app/data && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s CMD curl -fs localhost:8000/api/health || exit 1
CMD ["uvicorn", "--factory", "wearabout.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]

# ---- training image: worker (adds CPU PyTorch) --------------------------------
FROM serve AS train
USER root
COPY requirements/train.txt requirements/train.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/train.txt
USER app
HEALTHCHECK NONE
CMD ["python", "-m", "wearabout.worker"]
