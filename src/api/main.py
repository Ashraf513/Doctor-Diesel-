import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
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
from jose import JWTError, jwt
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
from src.api.db import (
    cache_explain_row,
    create_job,
    create_user,
    get_explain_row,
    get_job,
    init_db,
    prune_explain_rows,
    prune_jobs,
    purge_expired_revocations,
    revoke_jti,
    set_job_error,
    set_job_result,
)
from src.api.email_service import send_high_urgency_alert
from src.api.redaction import redact_entry
from src.api.schemas import (
    AgentAskResponse,
    AskRequest,
    AskResponse,
    AssistantRequest,
    AssistantResponse,
    AsyncJobResponse,
    BatchFeatureVector,
    BatchPredictionResult,
    DiagnosisFeedback,
    DiagnosisResult,
    FaultPrediction,
    FeatureInput,
    JobStatusResponse,
    LogoutRequest,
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
from src.integration.feature_parse import FeatureParseError, normalize_features
from src.integration.supervisor import run_diagnosis
from src.ml.predict import load_inference_artifacts, predict_fault, predict_fault_batch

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

# Async job + explain caches are persisted in the shared SQLite store (src.api.db),
# NOT in process memory, so they stay consistent across uvicorn workers: a job
# submitted on one worker is pollable on any other. Each is capacity-capped by
# pruning the oldest entries after a write.
_JOB_STORE_MAX = 500
_EXPLAIN_CACHE_MAX = 100

# Rate limiter — keyed by authenticated user when a valid bearer token is present,
# else by client IP.
# Disable via RATE_LIMIT_ENABLED=false (e.g. in tests, where many login calls
# from one client would otherwise trip the limit since storage is process-wide).
# For multi-worker deployments set RATE_LIMIT_STORAGE_URI (e.g. redis://...) so the
# limit is shared across workers; empty = in-memory (single-worker only).
_RATE_LIMIT_ENABLED = _settings.rate_limit_enabled


def _user_or_ip_key(request: Request) -> str:
    """Rate-limit key: per authenticated user (sub claim) when a valid bearer token
    is presented, else the client IP.

    Keying authenticated traffic by user id makes the limit correct behind a shared
    NAT / reverse proxy — where every client otherwise collapses to one source IP —
    and bounds the LLM spend any single account can drive on the costly endpoints
    (/ask, /diagnose, /assistant, /agent/ask). Unauthenticated endpoints
    (login/register/refresh) have no token and fall back to the IP, which is what
    brute-force protection wants. Best-effort and never raises: the token signature
    is verified (a forged token falls back to the IP and is rejected by the endpoint
    anyway), and any decode failure falls back to the IP.
    """
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[len("Bearer "):].strip()
        secret = os.environ.get("JWT_SECRET_KEY")
        if token and secret:
            try:
                claims = jwt.decode(
                    token, secret, algorithms=[os.environ.get("JWT_ALGORITHM", "HS256")]
                )
                sub = claims.get("sub")
                if sub:
                    return f"user:{sub}"
            except JWTError:
                pass
    return get_remote_address(request)


_limiter = Limiter(
    key_func=_user_or_ip_key,
    enabled=_RATE_LIMIT_ENABLED,
    storage_uri=_settings.rate_limit_storage_uri or None,
)

# Prometheus custom counter for fault type distribution
_fault_counter = Counter(
    "diesel_pdm_fault_predictions_total",
    "Total fault predictions by type and endpoint",
    ["endpoint", "fault_type"],
)

# Manager-only dependency (reused across privileged endpoints).
_manager_only = require_role("manager")


# Housekeeping: every logout / refresh-rotation inserts a row into the JWT
# blacklist (revoked_tokens). Without reaping, that table grows unbounded and is
# read on every authenticated request. This loop periodically deletes entries
# whose token has already expired (rejected by signature/expiry checks anyway).
# The blocking SQLite call is offloaded to a worker thread so it never stalls the
# event loop. Interval overridable via REVOCATION_PURGE_INTERVAL_S (default 1h).
_REVOCATION_PURGE_INTERVAL_S = int(os.environ.get("REVOCATION_PURGE_INTERVAL_S", "3600"))


async def _revocation_purge_loop(interval_s: int = _REVOCATION_PURGE_INTERVAL_S) -> None:
    while True:
        try:
            removed = await anyio.to_thread.run_sync(purge_expired_revocations)
            if removed:
                logger.info("Purged %d expired token revocations.", removed)
        except Exception as exc:  # noqa: BLE001 — housekeeping must never crash the app
            logger.warning("Revocation purge failed: %s", exc)
        await asyncio.sleep(interval_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_env()
    init_db()
    logger.info("User DB initialised.")
    purge_task = asyncio.create_task(_revocation_purge_loop())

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
    purge_task.cancel()
    try:
        await purge_task
    except asyncio.CancelledError:
        pass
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
    """Self-registration: create a new account and return a JWT.

    The client may pick a non-privileged role (`operator` or `engineer`, default
    `operator`). `manager` is rejected by the UserRegister schema (422) — accepting
    it here would let anyone mint themselves a manager token and take over the admin
    API. Manager accounts are created only via the manager-only POST /admin/users.
    """
    try:
        user = create_user(data.username, hash_password(data.password), data.role)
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
def logout(
    claims: dict = Depends(get_current_claims),
    body: LogoutRequest | None = None,
) -> dict:
    """Revoke the presented access token, and — if supplied — its refresh token.

    After logout the access token is rejected (401) on every authenticated
    endpoint, even though it has not yet expired. Pass the paired `refresh_token`
    in the body to revoke it too; otherwise it could still be exchanged for new
    access tokens until it expires, so the session would not be fully ended.
    An already-invalid/expired refresh token is ignored (it is unusable anyway).
    """
    revoke_jti(claims.get("jti"), claims.get("exp"))

    refresh_revoked = False
    if body is not None and body.refresh_token:
        try:
            refresh_claims = decode_token(body.refresh_token, expected_type="refresh")
        except HTTPException:
            refresh_claims = None
        if refresh_claims is not None:
            revoke_jti(refresh_claims.get("jti"), refresh_claims.get("exp"))
            refresh_revoked = True

    return {"status": "logged out", "refresh_revoked": refresh_revoked}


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


def _resolve_features(body: FeatureInput, rid: str | None) -> list[float]:
    """Normalize loose /predict + /diagnose input into a validated feature list.

    Accepts an array or a free-form string of values (deterministic parse first,
    Anthropic LLM fallback for messy/natural-language input). Maps failures to the
    same HTTP semantics the diagnosis endpoints already use: 422 for bad input,
    503 if the LLM fallback is needed but unconfigured, 502 if it fails transiently.
    """
    try:
        return normalize_features(body.features)
    except FeatureParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EnvironmentError as exc:
        logger.error("Feature-parse LLM configuration error rid=%s: %s", rid, exc)
        raise HTTPException(
            status_code=503, detail="LLM service is not configured. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("Feature-parse LLM service error rid=%s: %s", rid, exc)
        raise HTTPException(
            status_code=502,
            detail="The input-parsing service is temporarily unavailable. Please retry.",
        )


@app.post("/predict", response_model=FaultPrediction, tags=["diagnosis"])
@_limiter.limit("30/minute")
def predict_endpoint(
    request: Request,
    body: FeatureInput = Body(...),
    current_user: dict = Depends(get_current_user),
) -> FaultPrediction:
    """ML-only: fault type, confidence, severity from raw sensor features.

    `features` may be the array of {N_FEATURES} values or a free-form string of
    them (e.g. '1, 2, 3'); strings are normalized first (see _resolve_features).
    """
    t0 = time.perf_counter()
    rid = getattr(request.state, "request_id", None)
    raw_row = np.array(_resolve_features(body, rid), dtype=np.float32)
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
    # Cache raw_row for the explain endpoint (in the shared store so any worker can
    # serve the follow-up); key is echoed in the response so the caller can call
    # /predict/{request_id}/explain without reading response headers.
    cache_key = rid or str(uuid.uuid4())
    result["request_id"] = cache_key
    cache_explain_row(cache_key, raw_row.tolist())
    prune_explain_rows(_EXPLAIN_CACHE_MAX)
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

    # One vectorized pass over the whole batch instead of a sklearn call per row.
    rows = np.array(body.features, dtype=np.float32)
    results = predict_fault_batch(
        rows,
        _artifacts["pipeline"],
        _artifacts["clf"],
        _artifacts["reg"],
        _artifacts["encoder"],
    )
    for result in results:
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

    return match_figures(
        query,
        section_titles,
        index,
        store=_artifacts.get("figures_store"),
        limit=_settings.figures_max,
    )


@app.post("/diagnose", response_model=DiagnosisResult, tags=["diagnosis"])
@_limiter.limit("10/minute")
def diagnose_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    body: FeatureInput = Body(...),
    current_user: dict = Depends(get_current_user),
) -> DiagnosisResult:
    """Full predict→fix loop via LangGraph supervisor: fault prediction + RAG repair guidance.

    `features` may be the array of {N_FEATURES} values or a free-form string of
    them (e.g. '1, 2, 3'); strings are normalized first (see _resolve_features).
    """
    t0 = time.perf_counter()
    _rid = getattr(request.state, "request_id", None)
    raw_row = np.array(_resolve_features(body, _rid), dtype=np.float32)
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


# ── Unified assistant endpoint (routing + orchestration) ──────────────────────


@app.post("/assistant", response_model=AssistantResponse, tags=["assistant"])
@_limiter.limit("20/minute")
def assistant_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    body: AssistantRequest = Body(...),
    current_user: dict = Depends(get_current_user),
) -> AssistantResponse:
    """One entry point that routes free-text input to the right pipeline.

    Deterministic routing decides whether the input is sensor data (→ ML: classify
    fault + predict severity, answered by severity band) or a troubleshooting
    question (→ RAG over the Perkins manual, falling back to Claude web search when
    the manual doesn't cover it). The sensor path runs the same observability and
    HIGH-urgency alerting side-effects as /diagnose. Returns a structured markdown
    answer with a 'Sources Used:' section. See src/integration/router.run_assistant.
    """
    from src.integration.router import run_assistant

    t0 = time.perf_counter()
    _rid = getattr(request.state, "request_id", None)
    try:
        result = run_assistant(body.input, _artifacts)
    except FeatureParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except EnvironmentError as exc:
        logger.error("/assistant LLM configuration error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=503, detail="LLM service is not configured. Contact an administrator."
        )
    except RuntimeError as exc:
        logger.error("/assistant LLM service error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=502, detail="The assistant is temporarily unavailable. Please retry."
        )
    except ValueError as exc:
        # e.g. a strict-guardrail failure during generation.
        logger.error("/assistant generation error rid=%s: %s", _rid, exc)
        raise HTTPException(
            status_code=500, detail="Could not complete the request for the supplied input."
        )

    # Sensor-data path: run the same metrics / uncertain-queue / HIGH-urgency alert
    # side-effects /diagnose uses, so /assistant is not a blind spot for alerting.
    if result["path"] == "sensor_data":
        vi = _artifacts.get("version_info", {})
        model_version = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
        low_confidence = result["confidence"] < _CONFIDENCE_THRESHOLD
        _fault_counter.labels(endpoint="/assistant", fault_type=result["fault_type"]).inc()
        side_effect_result = {
            "fault_type": result["fault_type"],
            "confidence": result["confidence"],
            "severity": result["severity"],
            "urgency": result["urgency"],
            "repair_summary": result.get("repair_summary", ""),
            "sources": result["sources"],
            "model_version": model_version,
            "low_confidence": low_confidence,
            "request_id": _rid,
        }
        _maybe_queue_uncertain(_rid, np.array(result["raw_row"], dtype=np.float32), side_effect_result)
        if result["urgency"] == "HIGH":
            background_tasks.add_task(
                send_high_urgency_alert, dict(side_effect_result), dict(current_user)
            )

    _append_audit(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": "/assistant",
            "user_id": current_user["user_id"],
            "username": current_user["username"],
            "role": current_user["role"],
            "input": body.input[:200],
            "path": result["path"],
            "fault_type": result.get("fault_type"),
            "severity": result.get("severity"),
            "urgency": result.get("urgency"),
            "used_web_search": result["used_web_search"],
            "sources": result["sources"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        request_id=_rid,
    )
    # Build from named fields so internal keys (raw_row, confidence) never leak.
    return AssistantResponse(
        path=result["path"],
        answer=result["answer"],
        sources=result["sources"],
        fault_type=result.get("fault_type"),
        severity=result.get("severity"),
        severity_band=result.get("severity_band"),
        urgency=result.get("urgency"),
        used_web_search=result["used_web_search"],
    )


# ── Voice I/O endpoints (speech-to-text + text-to-speech) ─────────────────────


@app.get("/voice/status", tags=["assistant"])
def voice_status() -> dict:
    """Whether voice I/O is configured (AUDIO_ENABLED + OPENAI_API_KEY).

    Public and unauthenticated so the UI can *prime* the mic button before the
    user records — graying it out / showing a clear message up front instead of
    letting them speak and only then hit a 503. Mirrors the server-side gate the
    actual /voice/* endpoints enforce.
    """
    from src.api.audio import audio_enabled

    return {"enabled": audio_enabled()}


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
        # Offload the blocking Whisper call to a worker thread so it never stalls
        # the event loop (and with it every other in-flight request) — audit C-3.
        text = await anyio.to_thread.run_sync(
            transcribe_audio, data, audio.filename or "audio.wav"
        )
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
    import functools

    from src.api.audio import synthesize_speech, transcribe_audio

    data = await _read_upload(audio)
    try:
        # Offload the blocking Whisper call off the event loop — audit C-3.
        question = await anyio.to_thread.run_sync(
            transcribe_audio, data, audio.filename or "audio.wav"
        )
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

    # _answer_question runs a blocking Chroma query + LLM call; offload it too. It
    # has a keyword-only `endpoint`, so bind every argument with partial first
    # (anyio.to_thread.run_sync passes positional args only).
    result = await anyio.to_thread.run_sync(
        functools.partial(
            _answer_question, question, request, current_user, endpoint="/voice/ask"
        )
    )

    audio_b64: str | None = None
    if speak:
        try:
            spoken = await anyio.to_thread.run_sync(synthesize_speech, result["answer"])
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
    body: FeatureInput = Body(...),
    current_user: dict = Depends(get_current_user),
) -> StreamingResponse:
    """Full predict→fix loop with Server-Sent Events streaming of the repair summary.

    `features` may be the array of values or a free-form string of them.

    Yields three event types:
      1. data: {"fault_type": ..., "urgency": ..., "severity": ...}  ← immediately
      2. data: {"token": "..."}                                       ← repair text chunks
      3. data: {"sources": [...], "guardrail": {...}, "done": true}  ← final event

    The final event carries the guardrail verdict ({"passed", "issues"}) from
    validating the fully-streamed summary against the same checks /diagnose runs;
    under GUARDRAILS_STRICT a failed verdict adds a "warning" string.
    """
    rid = getattr(request.state, "request_id", None)
    raw_row = np.array(_resolve_features(body, rid), dtype=np.float32)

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

        # Stream through the shared generator so the SSE path gets the SAME prompt
        # caching, provider fallback, client timeout/retries, and post-stream
        # guardrail verdict as /diagnose — instead of a divergent inline call
        # (audit C-2). The final event carries {"sources", "guardrail", "done"}.
        from src.rag.generate import stream_repair_summary

        try:
            for event in stream_repair_summary(fault_type, severity, chunks):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001 — log detail, send the client a generic message
            logger.error("Diagnose-stream LLM error rid=%s: %s", rid, exc)
            yield f"data: {json.dumps({'token': '[The repair assistant is temporarily unavailable.]'})}\n\n"
            yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


# ── Async task queue endpoints ────────────────────────────────────────────────


def _run_diagnosis_job(job_id: str, raw_row: np.ndarray, artifacts: dict) -> None:
    """Background worker: runs full diagnosis and persists the result (shared store)."""
    try:
        result = run_diagnosis(raw_row, artifacts=artifacts)
        vi = artifacts.get("version_info", {})
        result["model_version"] = f"{vi.get('model_name', '?')}:{vi.get('clf_hash', '?')}"
        result["low_confidence"] = result["confidence"] < _CONFIDENCE_THRESHOLD
        set_job_result(job_id, result)
    except Exception as exc:
        set_job_error(job_id, str(exc))


@app.post("/diagnose/async", response_model=AsyncJobResponse, status_code=202, tags=["diagnosis"])
@_limiter.limit("10/minute")
def diagnose_async_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    body: FeatureInput = Body(...),
    current_user: dict = Depends(get_current_user),
) -> AsyncJobResponse:
    """Submit a diagnosis job; returns immediately with a job_id. Poll /diagnose/jobs/{job_id} for the result.

    `features` may be the array of values or a free-form string of them.
    """
    job_id = str(uuid.uuid4())
    rid = getattr(request.state, "request_id", None)
    raw_row = np.array(_resolve_features(body, rid), dtype=np.float32)
    create_job(job_id)
    prune_jobs(_JOB_STORE_MAX)
    background_tasks.add_task(_run_diagnosis_job, job_id, raw_row, dict(_artifacts))
    return AsyncJobResponse(job_id=job_id, status="pending")


@app.get("/diagnose/jobs/{job_id}", response_model=JobStatusResponse, tags=["diagnosis"])
def get_diagnosis_job(
    job_id: str,
    current_user: dict = Depends(get_current_user),
) -> JobStatusResponse:
    """Poll the status of an async diagnosis job."""
    job = get_job(job_id)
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


# Cache the SHAP TreeExplainer: constructing it is non-trivial and the classifier
# is stable for the process lifetime (a model swap requires a restart). Keyed on the
# clf object identity (`is`) — not id() — so a reloaded/different clf rebuilds and
# there is no id-reuse-after-GC hazard. Built lazily on the first /explain call.
_shap_explainer = None
_shap_explainer_clf = None


def _get_shap_explainer(clf):
    """Return a cached shap.TreeExplainer for clf, building it once per classifier."""
    global _shap_explainer, _shap_explainer_clf
    import shap

    if _shap_explainer is None or _shap_explainer_clf is not clf:
        _shap_explainer = shap.TreeExplainer(clf)
        _shap_explainer_clf = clf
    return _shap_explainer


def _winning_class_shap(shap_values, pred_class: int, n_features: int) -> np.ndarray:
    """Extract the predicted class's per-feature SHAP vector across SHAP output shapes.

    shap.TreeExplainer returns different layouts depending on the SHAP/XGBoost
    version: a list of per-class (n_samples, n_features) arrays (older API), a 3-D
    ndarray (modern multiclass, e.g. (n_samples, n_features, n_classes)), or a 2-D
    (n_samples, n_features) array (binary/single-output). The features axis is
    located by matching `n_features` so the class axis is never confused with the
    sample axis (the previous code assumed (n_classes, n_samples, n_features) and
    indexed the size-1 sample axis with a class index → IndexError).
    """
    if isinstance(shap_values, list):
        return np.asarray(shap_values[pred_class])[0]
    arr = np.asarray(shap_values)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:  # (n_samples, n_features)
        return arr[0]
    # 3-D: disambiguate the features axis by its length.
    if arr.shape[1] == n_features:  # (n_samples, n_features, n_classes)
        return arr[0, :, pred_class]
    if arr.shape[-1] == n_features:  # (n_samples, n_classes, n_features)
        return arr[0, pred_class, :]
    # Fallback: legacy (n_classes, n_samples, n_features) layout.
    return arr[pred_class][0]


@app.get("/predict/{request_id}/explain", tags=["diagnosis"])
def explain_prediction(
    request_id: str,
    top_k: int = 5,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Return top-k SHAP feature contributions for a cached prediction. Requires shap package."""
    cached_row = get_explain_row(request_id)
    if cached_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No cached prediction for request_id '{request_id}'. Cache holds the last {_EXPLAIN_CACHE_MAX} predictions.",
        )
    try:
        import shap  # noqa: F401 — import gate: yields a clean 501 if SHAP isn't installed
    except ImportError:
        raise HTTPException(
            status_code=501, detail="shap package not installed. Run: pip install shap"
        )

    from src.data.constants import FEATURE_NAMES_REDUCED

    raw_row = np.array(cached_row, dtype=np.float32)
    row_2d = raw_row.reshape(1, -1)
    try:
        row_transformed = _artifacts["pipeline"].transform(row_2d)
        clf = _artifacts["clf"]
        pred_class = int(np.argmax(clf.predict_proba(row_transformed)[0]))
        explainer = _get_shap_explainer(clf)
        class_shap = _winning_class_shap(
            explainer.shap_values(row_transformed), pred_class, row_transformed.shape[1]
        )
    except Exception as exc:  # noqa: BLE001 — surface a clean 500, not a raw stacktrace
        logger.error("SHAP explanation failed for rid=%s: %s", request_id, exc)
        raise HTTPException(status_code=500, detail="Could not compute the SHAP explanation.")

    # SHAP runs on the pipeline-TRANSFORMED row (the constant F_k block is already
    # dropped), so label with the reduced names — not FEATURE_NAMES[:n], which would
    # take the first n raw columns (including the dropped F_k) and mislabel everything
    # past the pressure stats. Fall back to positional names if the count diverges
    # (e.g. PCA is enabled, where original feature names no longer apply).
    n_features = len(class_shap)
    names = (
        FEATURE_NAMES_REDUCED
        if len(FEATURE_NAMES_REDUCED) == n_features
        else [f"feature_{i}" for i in range(n_features)]
    )
    top_indices = np.argsort(np.abs(class_shap))[::-1][:top_k]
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
