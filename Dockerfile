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
# Pinned to the tested versions (== in requirements.txt is satisfied by the CPU
# build, PEP 440: ==2.12.0 matches 2.12.0+cpu) so the image is reproducible.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install xgboost==3.2.0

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

# When this container runs BEHIND A TRUSTED REVERSE PROXY (nginx, an ALB, etc.),
# add proxy-header handling so the per-IP rate limit and request logs see the real
# client IP instead of the proxy's:
#   CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", \
#        "--proxy-headers", "--forwarded-allow-ips", "<proxy-ip-or-cidr>"]
# Do NOT use --forwarded-allow-ips=* when the port is exposed directly (as in the
# bundled docker-compose): it would let any client spoof X-Forwarded-For and evade
# the IP-based limit on the unauthenticated /auth/login + /auth/register endpoints.
# (Authenticated endpoints are already keyed per-user, so they are unaffected.)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
