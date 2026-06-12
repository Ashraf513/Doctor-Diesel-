import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.api.schemas import DiagnosisResult, FeatureVector, FaultPrediction
from src.data.constants import REPO_ROOT
from src.integration.supervisor import run_diagnosis
from src.ml.predict import load_inference_artifacts, predict_fault

logger = logging.getLogger("diesel_pdm.api")
logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=logging.INFO,
)

_artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML inference artifacts ...")
    pipeline, clf, reg, encoder = load_inference_artifacts()
    _artifacts["pipeline"] = pipeline
    _artifacts["clf"] = clf
    _artifacts["reg"] = reg
    _artifacts["encoder"] = encoder
    logger.info("ML artifacts loaded.")

    store_dir = os.environ.get("RAG_STORE_DIR", str(REPO_ROOT / "rag_store"))
    map_path = os.environ.get("FAULT_MAP_PATH", str(REPO_ROOT / "data" / "fault_section_map.json"))
    if Path(store_dir).exists():
        try:
            from src.rag.ingest import load_chroma_store
            from src.rag.retrieve import load_fault_section_map
            _artifacts["store"] = load_chroma_store(store_dir)
            _artifacts["fault_map"] = load_fault_section_map(map_path)
            logger.info("RAG store loaded (%s).", store_dir)
        except Exception as exc:
            logger.warning("RAG store not pre-loaded: %s", exc)

    yield
    _artifacts.clear()
    logger.info("Artifacts cleared on shutdown.")


app = FastAPI(
    title="Diesel PdM API",
    description="Diesel engine fault diagnosis + safe RAG-based repair retrieval",
    version="0.1.0",
    lifespan=lifespan,
)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/static/index.html")


@app.middleware("http")
async def log_latency(request: Request, call_next) -> Response:
    """Log method, path, status, and wall-clock latency for every request."""
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "%s %s → %d  %.1fms",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


@app.get("/health")
def health_check() -> dict:
    """Liveness probe — process is up."""
    return {"status": "ok"}


@app.get("/health/ready")
def readiness_check() -> dict:
    """Readiness probe — artifacts are loaded and the service can accept traffic."""
    if "pipeline" not in _artifacts:
        raise HTTPException(status_code=503, detail="ML artifacts not loaded")
    return {
        "status": "ready",
        "ml_loaded": True,
        "rag_loaded": "store" in _artifacts,
    }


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
    """Full predict→fix loop via LangGraph supervisor: fault prediction + RAG repair guidance."""
    raw_row = np.array(request.features, dtype=np.float32)
    try:
        result = run_diagnosis(raw_row, artifacts=_artifacts)
    except EnvironmentError as exc:
        raise HTTPException(status_code=503, detail=f"LLM configuration error: {exc}")
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"LLM service error: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=f"Diagnosis error: {exc}")
    return DiagnosisResult(**result)
