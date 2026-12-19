# Serves the trained LightGBM model with FastAPI.
# Build after training (the image copies models/):
#   uv run claims-freq train
#   docker build -t claims-freq .
#   docker run -p 8000:8000 claims-freq
FROM python:3.12-slim

# libgomp: OpenMP runtime that LightGBM needs on slim images.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.11.32

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev
COPY models ./models

ENV MODEL_PATH=/app/models/lgbm.joblib
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "claims_freq.api:app", "--host", "0.0.0.0", "--port", "8000"]
