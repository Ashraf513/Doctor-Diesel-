import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI

from src.api.schemas import DiagnosisResult, FeatureVector, FaultPrediction
from src.data.constants import REPO_ROOT
from src.integration.diagnose import diagnose
from src.ml.predict import load_inference_artifacts, predict_fault

_artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline, clf, reg, encoder = load_inference_artifacts()
    _artifacts["pipeline"] = pipeline
    _artifacts["clf"] = clf
    _artifacts["reg"] = reg
    _artifacts["encoder"] = encoder

    store_dir = os.environ.get("RAG_STORE_DIR", str(REPO_ROOT / "rag_store"))
    map_path = os.environ.get("FAULT_MAP_PATH", str(REPO_ROOT / "data" / "fault_section_map.json"))
    if Path(store_dir).exists():
        try:
            from src.rag.ingest import load_chroma_store
            from src.rag.retrieve import load_fault_section_map
            _artifacts["store"] = load_chroma_store(store_dir)
            _artifacts["fault_map"] = load_fault_section_map(map_path)
        except Exception as exc:
            # RAG store unusable at startup (missing dep, corrupt index, etc.).
            # diagnose() will load it lazily on first use via the module-level cache.
            print(f"[startup] RAG store not pre-loaded: {exc}")

    yield
    _artifacts.clear()


app = FastAPI(
    title="Diesel PdM API",
    description="Diesel engine fault diagnosis + safe RAG-based repair retrieval",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=FaultPrediction)
def predict_endpoint(request: FeatureVector) -> FaultPrediction:
    """ML-only: fault type, confidence, severity from raw sensor features."""
    raw_row = np.array(request.features, dtype=np.float32)
    result = predict_fault(
        raw_row,
        _artifacts["pipeline"],
        _artifacts["clf"],
        _artifacts["reg"],
        _artifacts["encoder"],
    )
    return FaultPrediction(**result)


@app.post("/diagnose", response_model=DiagnosisResult)
def diagnose_endpoint(request: FeatureVector) -> DiagnosisResult:
    """Full predict→fix loop: fault prediction + RAG repair guidance."""
    raw_row = np.array(request.features, dtype=np.float32)
    result = diagnose(raw_row, artifacts=_artifacts)
    return DiagnosisResult(**result)
