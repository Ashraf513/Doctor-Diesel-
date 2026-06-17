import json
import logging
import os
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

try:
    from dotenv import load_dotenv

    # override=False so real environment variables (e.g. container/secret-manager
    # injected) take precedence over any .env file on disk (audit M-4).
    load_dotenv(override=False)
except ImportError:
    pass

from src.api.admin import router as admin_router
from src.api.auth import (
    authenticate_user,
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_claims,
    get_current_user,
    hash_password,
    require_role,
)
from src.api.config import get_settings
from src.api.db import create_user, init_db, revoke_jti
from src.api.email_service import send_high_urgency_alert
from src.api.redaction import redact_entry
from src.api.schemas import (
    AgentAskResponse,
    AskRequest,
    AskResponse,
    AsyncJobResponse,
    BatchFeatureVector,
    BatchPredictionResult,
    DiagnosisFeedback,
    DiagnosisResult,
    FaultPrediction,
    FeatureVector,
    JobStatusResponse,
    RefreshRequest,
    SpeakRequest,
    Token,
    TranscriptionResponse,
    UserInfo,
    UserLogin,
    UserRegister,
    VoiceAskResponse,
)
from src.data.constants import REPO_ROOT
from src.integration.supervisor import run_diagnosis
from src.ml.predict import load_inference_artifacts, predict_fault

_settings = get_settings()

_AUDIT_PATH = Path(os.environ.get("AUDIT_LOG_PATH", str(REPO_ROOT / "data" / "audit.jsonl")))
_FEEDBACK_PATH = Path(
    os.environ.get("FEEDBACK_LOG_PATH", str(REPO_ROOT / "data" / "feedback.jsonl"))
)
_UNCERTAIN_PATH = Path(
    os.environ.get("UNCERTAIN_QUEUE_PATH", str(REPO_ROOT / "data" / "uncertain_queue.jsonl"))
)


def _configure_logging() -> None:
    try:
        from pythonjsonlogger.json import JsonFormatter

        handler = logging.StreamHandler()
        handler.setFormatter(
            JsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        root = logging.getLogger()
        root.handlers.clear()
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    except ImportError:
        logging.basicConfig(
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            level=logging.INFO,
        )


_configure_logging()
logger = logging.getLogger("diesel_pdm.api")

_CONFIDENCE_THRESHOLD = _settings.confidence_threshold

_REQUIRED_ENV_VARS: list[tuple[str, str]] = [
    ("JWT_SECRET_KEY", 'generate with: python -c "import secrets; print(secrets.token_hex(32))"'),
    ("ANTHROPIC_API_KEY", "get from https://console.anthropic.com"),
]
_OPTIONAL_ENV_VARS = ["LANGSMITH_API_KEY"]


def _validate_env() -> None:
    missing = [f"  {var}: {hint}" for var, hint in _REQUIRED_ENV_VARS if not os.environ.get(var)]
    if missing:
        raise RuntimeError(
            "STARTUP FAILED — missing required environment variables:\n" + "\n".join(missing)
        )
    for var in _OPTIONAL_ENV_VARS:
        if not os.environ.get(var):
            logger.warning("Optional env var %s not set — related feature disabled", var)


_artifacts: dict = {}

# Async job store — keyed by job_id, LRU-capped at 500 entries
_job_store: OrderedDict = OrderedDict()
_JOB_STORE_MAX = 500

# Explain cache — stores raw_row per request_id, LRU-capped at 100 entries
_explain_cache: OrderedDict = OrderedDict()
_EXPLAIN_CACHE_MAX = 100

# Rate limiter — keyed by client IP address.
# Disable via RATE_LIMIT_ENABLED=false (e.g. in tests, where many login calls
# from one client would otherwise trip the limit since storage is process-wide).
_RATE_LIMIT_ENABLED = _settings.rate_limit_enabled
_limiter = Limiter(key_func=get_remote_address, enabled=_RATE_LIMIT_ENABLED)

# Prometheus custom counter for fault type distribution
_fault_counter = Counter(
    "diesel_pdm_fault_predictions_total",
    "Total fault predictions by type and endpoint",
    ["endpoint", "fault_type"],
)

# Manager-only dependency (reused across privileged endpoints).
_manager_only = require_role("manager")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_env()
    init_db()
    logger.info("User DB initialised.")

    logger.info("Loading ML inference artifacts ...")
    pipeline, clf, reg, encoder, version_info = load_inference_artifacts()
    _artifacts["pipeline"] = pipeline
    _artifacts["clf"] = clf
    _artifacts["reg"] = reg
    _artifacts["encoder"] = encoder
    _artifacts["version_info"] = version_info
    logger.info(
        "ML artifacts loaded (model=%s clf=%s).",
        version_info["model_name"],
        version_info["clf_hash"],
    )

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

    # Manual figures (diagrams attached to answers). Naturally inert until the
    # figure store is built via `python -m src.rag.figures`.
    figures_store_dir = os.environ.get(
        "FIGURES_STORE_DIR", str(REPO_ROOT / "rag_store" / "figures")
    )
    figures_index_path = REPO_ROOT / "data" / "manual" / "figures_index.json"
    if (
        _settings.figures_enabled
        and Path(figures_store_dir).exists()
        and figures_index_path.exists()
    ):
        try:
            from src.rag.figures import load_figures_index, load_figures_store

            _artifacts["figures_index"] = load_figures_index(str(figures_index_path))
            _artifacts["figures_store"] = load_figures_store(figures_store_dir)
            logger.info("Figure store loaded (%d figures).", len(_artifacts["figures_index"]))
        except Exception as exc:
            logger.warning("Figure store not pre-loaded: %s", exc)

    # Agentic tool-calling entry point. Built once and reused; gated behind
    # AGENT_ENABLED so the app still starts when the agent is off or the LLM /
    # RAG store are unavailable.
    if _settings.agent_enabled:
        if "store" not in _artifacts:
            logger.warning("AGENT_ENABLED but RAG store not loaded — /agent/ask disabled.")
        elif not os.environ.get("ANTHROPIC_API_KEY"):
            logger.warning("AGENT_ENABLED but ANTHROPIC_API_KEY missing — /agent/ask disabled.")
        else:
            try:
                from src.agent.graph import build_agent

                _artifacts["agent"] = build_agent(_artifacts)
                logger.info("LangGraph ReAct agent built (/agent/ask enabled).")
            except Exception as exc:
                logger.warning("Agent not built: %s", exc)

    yield
    _artifacts.clear()
    logger.info("Artifacts cleared on shutdown.")


app = FastAPI(
    title="Diesel PdM API",
    description="Diesel engine fault diagnosis + safe RAG-based repair retrieval",
    version="0.1.0",
    lifespan=lifespan,
)
app.state.limiter = _limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

_cors_origins = _settings.cors_origins_list
# Never combine a wildcard origin with credentialed requests (audit H-1): the
# `*` + allow_credentials=True pairing is invalid per the CORS spec and widens
# the attack surface. When origins is wildcard, credentials are disabled; lock
# CORS_ALLOWED_ORIGINS to an explicit allow-list to use credentials.
_cors_wildcard = "*" in _cors_origins
if _cors_wildcard:
    logger.warning(
        "CORS is configured with a wildcard origin (CORS_ALLOWED_ORIGINS=*); "
        "credentials are disabled. Set an explicit origin allow-list for production."
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=not _cors_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(admin_router)

Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    excluded_handlers=["/metrics", "/health", "/health/ready"],
).instrument(app).expose(app, include_in_schema=False)

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/static/index.html")


@app.middleware("http")
async def request_id_and_latency(request: Request, call_next) -> Response:
    """Assign a correlation ID, log every request, and measure wall-clock latency."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "%s %s → %d  %.1fms  rid=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


def _append_jsonl(path: Path, entry: dict) -> None:
    """Append one JSON line to any JSONL file. Non-blocking best-effort write.

    Free-text fields are PII-redacted first (no-op unless REDACTION_ENABLED).
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(redact_entry(entry)) + "\n")
    except Exception as exc:
        logger.warning("JSONL write failed (%s): %s", path.name, exc)


def _append_audit(entry: dict, request_id: str | None = None) -> None:
    """Append one JSON line to the audit log. Non-blocking best-effort write."""
    if request_id:
        entry["request_id"] = request_id
    _append_jsonl(_AUDIT_PATH, entry)


def _maybe_queue_uncertain(
    request_id: str | None,
    raw_row: np.ndarray,
    result: dict,
) -> None:
    """Write a low-confidence prediction to the uncertain queue for human review."""
    if not result.get("low_confidence"):
        return
    sample_id = str(uuid.uuid4())
    _append_jsonl(
        _UNCERTAIN_PATH,
        {
            "id": sample_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": request_id or "",
            "raw_features": raw_row.tolist(),
            "predicted_fault": result["fault_type"],
            "confidence": result["confidence"],
            "severity": result["severity"],
            "corrected_label": None,
        },
    )


# ── Auth endpoints ────────────────────────────────────────────────────────────


@app.post("/auth/login", response_model=Token, tags=["auth"])
@_limiter.limit("10/minute")
def login(request: Request, credentials: UserLogin) -> Token:
    """Exchange username + password for a JWT access token."""
    user = authenticate_user(credentials.username, credentials.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access = create_access_token(user["id"], user["username"], user["role"])
    refresh = create_refresh_token(user["id"], user["username"], user["role"])
    return Token(access_token=access, refresh_token=refresh, role=user["role"])


@app.post("/auth/register", response_model=Token, tags=["auth"])
@_limiter.limit("5/minute")
def register(request: Request, data: UserRegister) -> Token:
    """Self-registration: create a new low-privilege account and return a JWT.

    Self-registration ALWAYS creates an `operator`. The role is server-assigned,
    never taken from the request — accepting a client-supplied role here would let
    anyone mint themselves a `manager` token and take over the admin API.
    """
    try:
        user = create_user(data.username, hash_password(data.password), "operator")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    access = create_access_token(user["id"], user["username"], user["role"])
    refresh = create_refresh_token(user["id"], user["username"], user["role"])
    return Token(access_token=access, refresh_token=refresh, role=user["role"])


@app.get("/auth/me", response_model=UserInfo, tags=["auth"])
def me(current_user: dict = Depends(get_current_user)) -> UserInfo:
    """Return the identity of the bearer token holder."""
    return UserInfo(**current_user)


@app.post("/auth/refresh", response_model=Token, tags=["auth"])
@_limiter.limit("30/minute")
def refresh_endpoint(request: Request, body: RefreshRequest) -> Token:
    """Exchange a valid refresh token for a new access + refresh token pair.

    Implements refresh-token rotation: the presented refresh token is revoked
    (blacklisted) and a brand-new refresh token is returned. A stolen-and-reused
    old refresh token therefore fails after the first legitimate refresh.
    """
    claims = decode_token(body.refresh_token, expected_type="refresh")
    # Rotate: revoke the consumed refresh token so it cannot be replayed.
    revoke_jti(claims.get("jti"), claims.get("exp"))
    access = create_access_token(claims["user_id"], claims["username"], claims["role"])
    refresh = create_refresh_token(claims["user_id"], claims["username"], claims["role"])
    return Token(access_token=access, refresh_token=refresh, role=claims["role"])


@app.post("/auth/logout", tags=["auth"])
def logout(claims: dict = Depends(get_current_claims)) -> dict:
    """Revoke the presented token by blacklisting its jti.

    After logout the same token is rejected (401) on every authenticated
    endpoint, even though it has not yet expired.
    """
    revoke_jti(claims.get("jti"), claims.get("exp"))
    return {"status": "logged out"}


# ── Health probes (unauthenticated — Docker healthcheck must not need a token) ──


@app.get("/health")
def health_check() -> dict:
    """Liveness probe — process is up."""
    return {"status": "ok"}


@app.get("/health/ready")
def readiness_check() -> dict:
    """Readiness probe — artifacts are loaded and the service can accept traffic."""
    if "pipeline" not in _artifacts:
        raise HTTPException(status_code=503, detail="ML artifacts not loaded")
    vi = _artifacts.get("version_info", {})
    return {
        "status": "ready",
        "ml_loaded": True,
        "rag_loaded": "store" in _artifacts,
        "model_version": vi,
    }


# ── ML endpoints (authenticated) ─────────────────────────────────────────────


@app.post("/predict", response_model=FaultPrediction, tags=["diagnosis"])
@_limiter.limit("30/minute")
def predict_endpoint(
    request: Request,
    body: FeatureVector = Body(...),
    current_user: dict = Depends(get_current_user),
) -> FaultPrediction:
    """ML-only: fault type, confidence, severity from raw sensor features."""
    t0 = time.perf_counter()
    raw_row = np.array(body.features, dtype=np.float32)
    result = predict_fault(
        raw_row,
        _artifacts["pipeline"],
        _artifacts["clf"],
        _artifacts["reg"],
        _artifacts["encoder"],
    )
    vi = _artifacts.get("version_info", {})
    result["model_version"] = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
    result["low_confidence"] = result["confidence"] < _CONFIDENCE_THRESHOLD
    rid = getattr(request.state, "request_id", None)
    _fault_counter.labels(endpoint="/predict", fault_type=result["fault_type"]).inc()
    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/predict",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "fault_type": result["fault_type"],
            "confidence": result["confidence"],
            "severity": result["severity"],
            "urgency": None,
            "model_version": result["model_version"],
            "low_confidence": result["low_confidence"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        request_id=rid,
    )
    _maybe_queue_uncertain(rid, raw_row, result)
    # Cache raw_row for explain endpoint; key is echoed in response so caller
    # can call /predict/{request_id}/explain without reading response headers.
    cache_key = rid or str(uuid.uuid4())
    result["request_id"] = cache_key
    _explain_cache[cache_key] = raw_row
    if len(_explain_cache) > _EXPLAIN_CACHE_MAX:
        _explain_cache.popitem(last=False)
    return FaultPrediction(**result)


@app.post("/predict/batch", response_model=BatchPredictionResult, tags=["diagnosis"])
@_limiter.limit("5/minute")
def predict_batch_endpoint(
    request: Request,
    body: BatchFeatureVector = Body(...),
    current_user: dict = Depends(get_current_user),
) -> BatchPredictionResult:
    """Batch ML-only: predict fault type + severity for up to 100 feature rows at once."""
    t0 = time.perf_counter()
    predictions: list[FaultPrediction] = []
    vi = _artifacts.get("version_info", {})
    model_version = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"

    for row_list in body.features:
        raw_row = np.array(row_list, dtype=np.float32)
        result = predict_fault(
            raw_row,
            _artifacts["pipeline"],
            _artifacts["clf"],
            _artifacts["reg"],
            _artifacts["encoder"],
        )
        result["model_version"] = model_version
        result["low_confidence"] = result["confidence"] < _CONFIDENCE_THRESHOLD
        _fault_counter.labels(endpoint="/predict/batch", fault_type=result["fault_type"]).inc()
        predictions.append(FaultPrediction(**result))

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/predict/batch",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "batch_size": len(predictions),
            "model_version": model_version,
            "latency_ms": latency_ms,
        },
        request_id=getattr(request.state, "request_id", None),
    )
    return BatchPredictionResult(
        predictions=predictions,
        count=len(predictions),
        latency_ms=latency_ms,
    )


def _match_response_figures(
    query: str, section_titles: list[str], skip: bool = False
) -> list[dict]:
    """Attach confident manual diagrams to a response.

    No-op (returns []) when the figure store was not built/loaded, so the feature
    is naturally inert until `python -m src.rag.figures` has run.
    """
    if skip:
        return []
    index = _artifacts.get("figures_index")
    if not index:
        return []
    from src.rag.figures import match_figures

    return match_figures(query, section_titles, index, store=_artifacts.get("figures_store"))


@app.post("/diagnose", response_model=DiagnosisResult, tags=["diagnosis"])
@_limiter.limit("10/minute")
def diagnose_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    body: FeatureVector = Body(...),
    current_user: dict = Depends(get_current_user),
) -> DiagnosisResult:
    """Full predict→fix loop via LangGraph supervisor: fault prediction + RAG repair guidance."""
    t0 = time.perf_counter()
    raw_row = np.array(body.features, dtype=np.float32)
    _rid = getattr(request.state, "request_id", None)
    try:
        result = run_diagnosis(raw_row, artifacts=_artifacts)
    except EnvironmentError as exc:
        # Detail is logged server-side; the client gets a generic message (audit M-1).
        logger.error("Diagnosis LLM configuration error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=503, detail="LLM service is not configured. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("Diagnosis LLM service error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=502,
            detail="The diagnosis service is temporarily unavailable. Please retry.",
        )
    except ValueError as exc:
        logger.error("Diagnosis error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=500, detail="Could not complete the diagnosis for the supplied input."
        )
    vi = _artifacts.get("version_info", {})
    result["model_version"] = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
    result["low_confidence"] = result["confidence"] < _CONFIDENCE_THRESHOLD
    rid = getattr(request.state, "request_id", None)
    result["request_id"] = rid
    _fault_counter.labels(endpoint="/diagnose", fault_type=result["fault_type"]).inc()
    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/diagnose",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "fault_type": result["fault_type"],
            "confidence": result["confidence"],
            "severity": result["severity"],
            "urgency": result.get("urgency"),
            "model_version": result["model_version"],
            "low_confidence": result["low_confidence"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        request_id=rid,
    )
    _maybe_queue_uncertain(rid, raw_row, result)
    # Fire-and-forget HIGH-urgency alert; runs after the response is sent and
    # never affects the request outcome (no-op unless EMAIL_ALERTS_ENABLED).
    if result.get("urgency") == "HIGH":
        background_tasks.add_task(send_high_urgency_alert, dict(result), dict(current_user))
    result["figures"] = _match_response_figures(
        f"{result.get('fault_type', '')} {result.get('repair_summary', '')}",
        [c.get("section_title", "") for c in result.get("retrieved_chunks", [])],
        skip=result.get("fault_type") == "Normal",
    )
    return DiagnosisResult(**result)


# ── Open field Q&A endpoint ───────────────────────────────────────────────────


@app.post("/ask", response_model=AskResponse, tags=["assistant"])
@_limiter.limit("20/minute")
def ask_endpoint(
    request: Request,
    body: AskRequest = Body(...),
    current_user: dict = Depends(get_current_user),
) -> AskResponse:
    """Answer a free-text field question (e.g. "how do I change the oil filter?").

    Retrieves relevant Perkins manual sections and asks the LLM for a grounded,
    safety-first answer. The prompt is scope-limited to diesel engine / generator
    technical and repair topics; off-topic questions are declined by the model.
    """
    result = _answer_question(body.question, request, current_user, endpoint="/ask")
    return AskResponse(**result)


def _answer_question(
    question: str,
    request: Request,
    current_user: dict,
    *,
    endpoint: str,
) -> dict:
    """Shared RAG assistant pipeline: retrieve → generate → audit → attach figures.

    Used by both the text endpoint (/ask) and the voice endpoint (/voice/ask) so a
    spoken question goes through exactly the same grounding, scope, and guardrails
    as a typed one. Returns {answer, sources, figures}. Raises HTTPException with
    the same status codes /ask has always used (503 unconfigured, 502 transient).
    """
    t0 = time.perf_counter()
    store = _artifacts.get("store")
    if store is None:
        raise HTTPException(
            status_code=503, detail="RAG store not available — cannot answer questions"
        )

    from src.rag.generate import generate_answer
    from src.rag.retrieve import retrieve

    chunks = retrieve(question, store, k=5)
    _rid = getattr(request.state, "request_id", None)
    try:
        result = generate_answer(question, chunks)
    except EnvironmentError as exc:
        logger.error("%s LLM configuration error rid=%s: %s", endpoint, _rid, exc)
        raise HTTPException(
            status_code=503, detail="LLM service is not configured. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("%s LLM service error rid=%s: %s", endpoint, _rid, exc)
        raise HTTPException(
            status_code=502, detail="The assistant is temporarily unavailable. Please retry."
        )

    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": endpoint,
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "question": question[:200],
            "sources": result["sources"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        request_id=_rid,
    )
    result["figures"] = _match_response_figures(
        question, [c.get("section_title", "") for c in chunks]
    )
    return result


@app.post("/agent/ask", response_model=AgentAskResponse, tags=["assistant"])
@_limiter.limit("20/minute")
def agent_ask_endpoint(
    request: Request,
    body: AskRequest = Body(...),
    current_user: dict = Depends(get_current_user),
) -> AgentAskResponse:
    """Agentic answer: a LangGraph ReAct agent decides which tools to call
    (search the manual, look up a fault's repair, run a sensor diagnosis) and
    loops until it can answer. Unlike /ask (a fixed retrieve->generate pipeline),
    the model drives its own control flow. Gated behind AGENT_ENABLED.
    """
    if not _settings.agent_enabled:
        raise HTTPException(
            status_code=404, detail="Agent endpoint is disabled (set AGENT_ENABLED=true)."
        )
    agent = _artifacts.get("agent")
    if agent is None:
        raise HTTPException(
            status_code=503, detail="Agent not available — RAG store or LLM not configured."
        )

    from src.agent.graph import run_agent

    t0 = time.perf_counter()
    _rid = getattr(request.state, "request_id", None)
    try:
        result = run_agent(agent, body.question)
    except EnvironmentError as exc:
        logger.error("/agent/ask LLM configuration error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=503, detail="LLM service is not configured. Contact an administrator."
        )
    except Exception as exc:  # noqa: BLE001 — any agent/LLM failure is a transient 502
        logger.error("/agent/ask agent error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=502, detail="The assistant is temporarily unavailable. Please retry."
        )

    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/agent/ask",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "question": body.question[:200],
            "sources": result["sources"],
            "tools_used": result["tools_used"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        request_id=_rid,
    )
    return AgentAskResponse(**result)


# ── Voice I/O endpoints (speech-to-text + text-to-speech) ─────────────────────


async def _read_upload(audio: UploadFile) -> bytes:
    """Read an uploaded audio file, mapping audio.py's errors to HTTP codes."""
    from src.api.audio import MAX_AUDIO_BYTES

    data = await audio.read()
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (limit 25 MB).")
    return data


@app.post("/voice/transcribe", response_model=TranscriptionResponse, tags=["assistant"])
@_limiter.limit("20/minute")
async def voice_transcribe(
    request: Request,
    audio: UploadFile = File(..., description="Spoken audio (wav/mp3/m4a/webm/…)"),
    current_user: dict = Depends(get_current_user),
) -> TranscriptionResponse:
    """Speech-to-text: upload spoken audio, get the transcript back (Whisper)."""
    from src.api.audio import transcribe_audio

    data = await _read_upload(audio)
    try:
        text = transcribe_audio(data, filename=audio.filename or "audio.wav")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EnvironmentError as exc:
        logger.error("/voice/transcribe not configured: %s", exc)
        raise HTTPException(
            status_code=503, detail="Voice features are not enabled. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("/voice/transcribe failed: %s", exc)
        raise HTTPException(
            status_code=502, detail="Transcription is temporarily unavailable. Please retry."
        )
    return TranscriptionResponse(text=text)


@app.post("/speak", tags=["assistant"])
@_limiter.limit("20/minute")
def speak_endpoint(
    request: Request,
    body: SpeakRequest = Body(...),
    current_user: dict = Depends(get_current_user),
) -> Response:
    """Text-to-speech: turn text into spoken MP3 audio (returned as audio/mpeg)."""
    from src.api.audio import synthesize_speech

    try:
        audio_bytes = synthesize_speech(body.text, voice=body.voice)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EnvironmentError as exc:
        logger.error("/speak not configured: %s", exc)
        raise HTTPException(
            status_code=503, detail="Voice features are not enabled. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("/speak failed: %s", exc)
        raise HTTPException(
            status_code=502, detail="Speech synthesis is temporarily unavailable. Please retry."
        )
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.post("/voice/ask", response_model=VoiceAskResponse, tags=["assistant"])
@_limiter.limit("20/minute")
async def voice_ask(
    request: Request,
    audio: UploadFile = File(..., description="Spoken question (wav/mp3/m4a/webm/…)"),
    speak: bool = Form(True, description="Also synthesize the answer to speech"),
    current_user: dict = Depends(get_current_user),
) -> VoiceAskResponse:
    """Full voice loop: speak a question → grounded answer (+ optional spoken reply).

    The audio is transcribed (Whisper), the transcript runs through the very same
    RAG assistant pipeline as /ask, and — unless speak=false — the answer is read
    back as MP3, returned base64-encoded in `audio_base64`. If TTS fails, the text
    answer is still returned (audio_base64 stays null), so voice output never takes
    the answer down.
    """
    import base64

    from src.api.audio import synthesize_speech, transcribe_audio

    data = await _read_upload(audio)
    try:
        question = transcribe_audio(data, filename=audio.filename or "audio.wav")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EnvironmentError as exc:
        logger.error("/voice/ask not configured: %s", exc)
        raise HTTPException(
            status_code=503, detail="Voice features are not enabled. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("/voice/ask transcription failed: %s", exc)
        raise HTTPException(
            status_code=502, detail="Transcription is temporarily unavailable. Please retry."
        )

    result = _answer_question(question, request, current_user, endpoint="/voice/ask")

    audio_b64: str | None = None
    if speak:
        try:
            spoken = synthesize_speech(result["answer"])
            audio_b64 = base64.b64encode(spoken).decode("ascii")
        except Exception as exc:  # noqa: BLE001 — TTS is best-effort, never fatal
            logger.warning("/voice/ask TTS failed (returning text only): %s", exc)

    return VoiceAskResponse(question=question, audio_base64=audio_b64, **result)


# ── RAG store management ──────────────────────────────────────────────────────


@app.post("/admin/rag/clear", tags=["admin"])
def clear_rag_store(
    request: Request,
    current_user: dict = Depends(_manager_only),
) -> dict:
    """Wipe the RAG vector store (manager only).

    Deletes every chunk from the Perkins manual collection and drops the
    in-memory store handle so /ask and /diagnose stop serving stale results.
    Rebuild afterwards with: `python -m src.rag.ingest`.
    """
    store_dir = os.environ.get("RAG_STORE_DIR", str(REPO_ROOT / "rag_store"))
    rid = getattr(request.state, "request_id", None)
    if not Path(store_dir).exists():
        raise HTTPException(status_code=404, detail="RAG store not found — nothing to clear.")
    try:
        from src.rag.ingest import clear_chroma_store

        removed = clear_chroma_store(store_dir)
    except Exception as exc:
        logger.error("RAG clear failed rid=%s: %s", rid, exc)
        raise HTTPException(status_code=500, detail="Could not clear the RAG store.")

    # Drop in-memory handles so the running server reflects the empty store.
    _artifacts.pop("store", None)
    _artifacts.pop("fault_map", None)
    from src.integration.supervisor import reset_rag_cache

    reset_rag_cache()

    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/admin/rag/clear",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "chunks_removed": removed,
        },
        request_id=rid,
    )
    logger.info(
        "RAG store cleared (%d chunks) by user=%s rid=%s", removed, current_user["username"], rid
    )
    return {"status": "cleared", "chunks_removed": removed, "store_dir": store_dir}


# ── Feedback endpoint ─────────────────────────────────────────────────────────


@app.post("/diagnose/{request_id}/feedback", tags=["diagnosis"])
def submit_feedback(
    request_id: str,
    body: DiagnosisFeedback,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Submit thumbs-up (1) or thumbs-down (-1) feedback on a diagnosis. Any authenticated user."""
    _append_jsonl(
        _FEEDBACK_PATH,
        {
            "request_id": request_id,
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "rating": body.rating,
            "comment": body.comment,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return {"status": "recorded", "request_id": request_id, "rating": body.rating}


# ── Streaming diagnose endpoint ───────────────────────────────────────────────


@app.post("/diagnose/stream", tags=["diagnosis"])
@_limiter.limit("10/minute")
def diagnose_stream_endpoint(
    request: Request,
    body: FeatureVector = Body(...),
    current_user: dict = Depends(get_current_user),
) -> StreamingResponse:
    """Full predict→fix loop with Server-Sent Events streaming of the repair summary.

    Yields three event types:
      1. data: {"fault_type": ..., "urgency": ..., "severity": ...}  ← immediately
      2. data: {"token": "..."}                                       ← repair text chunks
      3. data: {"sources": [...], "done": true}                      ← final event
    """
    raw_row = np.array(body.features, dtype=np.float32)

    # Run ML synchronously first (fast) so we can emit fault+urgency immediately
    ml_result = predict_fault(
        raw_row,
        _artifacts["pipeline"],
        _artifacts["clf"],
        _artifacts["reg"],
        _artifacts["encoder"],
    )
    vi = _artifacts.get("version_info", {})
    ml_result["model_version"] = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
    ml_result["low_confidence"] = ml_result["confidence"] < _CONFIDENCE_THRESHOLD

    from src.integration.diagnose import determine_urgency

    fault_type = ml_result["fault_type"]
    severity = ml_result["severity"]
    urgency = "NONE" if fault_type == "Normal" else determine_urgency(severity, fault_type)

    def _event_stream():
        # Emit ML result immediately
        yield f"data: {json.dumps({'fault_type': fault_type, 'urgency': urgency, 'severity': severity, 'confidence': ml_result['confidence']})}\n\n"

        if fault_type == "Normal":
            yield f"data: {json.dumps({'token': 'No fault detected. Engine operating normally.'})}\n\n"
            yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"
            return

        store = _artifacts.get("store")
        fault_map = _artifacts.get("fault_map")
        if store is None or fault_map is None:
            yield f"data: {json.dumps({'token': '[RAG store not available]'})}\n\n"
            yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"
            return

        from src.rag.retrieve import retrieve_for_fault

        chunks = retrieve_for_fault(fault_type, fault_map, store, k=5)
        if not chunks:
            yield f"data: {json.dumps({'token': '[No manual sections retrieved]'})}\n\n"
            yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"
            return

        import anthropic

        from src.rag.generate import _DEFAULT_MODEL, build_repair_prompt

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            yield f"data: {json.dumps({'token': '[ANTHROPIC_API_KEY not set]'})}\n\n"
            yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"
            return

        client = anthropic.Anthropic(api_key=api_key)
        model = os.environ.get("CLAUDE_MODEL", _DEFAULT_MODEL)
        prompt = build_repair_prompt(fault_type, severity, chunks)
        try:
            with client.messages.stream(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text_chunk in stream.text_stream:
                    yield f"data: {json.dumps({'token': text_chunk})}\n\n"
        except Exception as exc:
            # Log the detail; send the client only a generic message (audit M-1).
            logger.error("Diagnose-stream LLM error: %s", exc)
            yield f"data: {json.dumps({'token': '[The repair assistant is temporarily unavailable.]'})}\n\n"

        sources = sorted({c.get("section_title", "Unknown") for c in chunks})
        yield f"data: {json.dumps({'sources': sources, 'done': True})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


# ── Async task queue endpoints ────────────────────────────────────────────────


def _run_diagnosis_job(job_id: str, raw_row: np.ndarray, artifacts: dict) -> None:
    """Background worker: runs full diagnosis and stores result in _job_store."""
    try:
        result = run_diagnosis(raw_row, artifacts=artifacts)
        vi = artifacts.get("version_info", {})
        result["model_version"] = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
        result["low_confidence"] = result["confidence"] < _CONFIDENCE_THRESHOLD
        _job_store[job_id]["status"] = "done"
        _job_store[job_id]["result"] = result
    except Exception as exc:
        _job_store[job_id]["status"] = "error"
        _job_store[job_id]["error"] = str(exc)


@app.post("/diagnose/async", response_model=AsyncJobResponse, status_code=202, tags=["diagnosis"])
@_limiter.limit("10/minute")
def diagnose_async_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    body: FeatureVector = Body(...),
    current_user: dict = Depends(get_current_user),
) -> AsyncJobResponse:
    """Submit a diagnosis job; returns immediately with a job_id. Poll /diagnose/jobs/{job_id} for the result."""
    job_id = str(uuid.uuid4())
    raw_row = np.array(body.features, dtype=np.float32)
    _job_store[job_id] = {"status": "pending", "result": None, "error": None}
    if len(_job_store) > _JOB_STORE_MAX:
        _job_store.popitem(last=False)
    background_tasks.add_task(_run_diagnosis_job, job_id, raw_row, dict(_artifacts))
    return AsyncJobResponse(job_id=job_id, status="pending")


@app.get("/diagnose/jobs/{job_id}", response_model=JobStatusResponse, tags=["diagnosis"])
def get_diagnosis_job(
    job_id: str,
    current_user: dict = Depends(get_current_user),
) -> JobStatusResponse:
    """Poll the status of an async diagnosis job."""
    job = _job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found (may have expired)")
    result_data = job.get("result")
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        result=DiagnosisResult(**result_data) if result_data else None,
        error=job.get("error"),
    )


# ── Explainability endpoint ───────────────────────────────────────────────────


@app.get("/predict/{request_id}/explain", tags=["diagnosis"])
def explain_prediction(
    request_id: str,
    top_k: int = 5,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Return top-k SHAP feature contributions for a cached prediction. Requires shap package."""
    raw_row = _explain_cache.get(request_id)
    if raw_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No cached prediction for request_id '{request_id}'. Cache holds the last {_EXPLAIN_CACHE_MAX} predictions.",
        )
    try:
        import shap
    except ImportError:
        raise HTTPException(
            status_code=501, detail="shap package not installed. Run: pip install shap"
        )

    from src.data.constants import FEATURE_NAMES

    row_2d = raw_row.reshape(1, -1)
    row_transformed = _artifacts["pipeline"].transform(row_2d)
    clf = _artifacts["clf"]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(row_transformed)
    # shap_values shape: (n_classes, n_samples, n_features) for XGBoost multi-class
    # Use the winning class's SHAP values
    import numpy as _np

    pred_class = int(_np.argmax(clf.predict_proba(row_transformed)[0]))
    if isinstance(shap_values, list):
        class_shap = _np.array(shap_values[pred_class])[0]
    else:
        class_shap = shap_values[0] if shap_values.ndim == 2 else shap_values[pred_class][0]

    n_features = len(class_shap)
    names = (
        FEATURE_NAMES[:n_features] if FEATURE_NAMES else [f"feature_{i}" for i in range(n_features)]
    )
    top_indices = _np.argsort(_np.abs(class_shap))[::-1][:top_k]
    contributions = [
        {
            "feature_index": int(i),
            "feature_name": names[i],
            "shap_value": round(float(class_shap[i]), 6),
            "direction": "increases" if class_shap[i] > 0 else "decreases",
        }
        for i in top_indices
    ]
    return {"request_id": request_id, "top_k": top_k, "contributions": contributions}
