FROM python:3.12-slim-bookworm

# Patch system packages to clear known CVEs in the base image
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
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
