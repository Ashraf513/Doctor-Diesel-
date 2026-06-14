# ── Stage 1: dependency builder ───────────────────────────────────────────────
# Install all Python packages into an isolated venv so the final stage only
# copies the venv and not build tools / pip caches.
FROM python:3.11-slim-bookworm AS builder

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Install heavy stable packages in their own layer — stays cached even when requirements.txt changes.
# torch CPU wheel ~180 MB (vs 2+ GB GPU), xgboost ~130 MB. Both rarely change versions.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install xgboost>=2.1.0

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# ── Stage 2: runtime image ─────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

# Patch remaining OS packages
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the pre-built venv — no compiler, no pip, no build cache
COPY --from=builder /venv /venv
ENV PATH="/venv/bin:$PATH"

COPY src/ ./src/
COPY eval/ ./eval/
COPY data/fault_section_map.json ./data/
# Trained artifacts are mounted at runtime via docker-compose volumes:
#   data/processed/   → feature_pipeline.pkl, label_encoder.pkl
#   src/ml/models/    → xgb_classifier.pkl, xgb_regressor.pkl
#   rag_store/        → ChromaDB collection

# Run as non-root for security
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
