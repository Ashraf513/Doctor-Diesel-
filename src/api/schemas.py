import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src.data.constants import N_FEATURES

# ── Auth schemas ──────────────────────────────────────────────────────────────


class UserLogin(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    refresh_token: Optional[str] = Field(
        default=None,
        description="Long-lived token; exchange at /auth/refresh for a new access token",
    )


class RefreshRequest(BaseModel):
    refresh_token: str


class UserInfo(BaseModel):
    user_id: int
    username: str
    role: str


class UserRegister(BaseModel):
    """Self-registration payload.

    Note: there is deliberately NO `role` field. Self-registration always creates
    the lowest-privilege `operator` account; a client cannot choose its own role
    (that would be a privilege-escalation path). Elevation to engineer/manager is
    only possible via the authenticated, manager-only POST /admin/users endpoint.
    Any `role` sent by a client is ignored.
    """

    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(min_length=8)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(min_length=8)
    role: Literal["operator", "engineer", "manager"]


class UserRecord(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: str


class FeatureVector(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=N_FEATURES,
        max_length=N_FEATURES,
        description=f"{N_FEATURES} engine sensor features in the order defined by DATA_CONTRACT.md",
    )

    @field_validator("features")
    @classmethod
    def features_must_be_finite(cls, v: list[float]) -> list[float]:
        if any(not math.isfinite(x) for x in v):
            raise ValueError("All features must be finite (no inf or nan values)")
        return v


class FaultPrediction(BaseModel):
    fault_type: str
    confidence: float
    severity: float
    model_version: str = Field(
        default="",
        description="Short identifier of the model that produced this prediction (e.g. 'xgboost:a1b2c3d4')",
    )
    low_confidence: bool = Field(
        default=False,
        description="True when confidence is below CONFIDENCE_THRESHOLD (default 0.7)",
    )
    request_id: Optional[str] = Field(
        default=None, description="Echo of X-Request-ID used for /predict/{request_id}/explain"
    )


class RetrievedChunk(BaseModel):
    section_title: str = Field(description="Manual section heading")
    excerpt: str = Field(description="First ~400 chars of the retrieved section text")
    score: float = Field(description="Cosine similarity score (0–1, higher = more relevant)")
    source: str = Field(description="Document the chunk was retrieved from")


class FigureRef(BaseModel):
    """A manual illustration matched to an answer (grounded in the same section)."""

    graphic_id: str = Field(description="Perkins graphic id, e.g. g00908788")
    caption: str = Field(default="", description="Figure caption text from the manual")
    section_title: str = Field(description="Troubleshooting section the figure belongs to")
    image_url: str = Field(description="Served path, e.g. /static/figures/g00908788.jpg")
    page: Optional[int] = Field(default=None, description="1-based manual page number")
    score: Optional[float] = Field(
        default=None, description="Caption-match similarity (None for section-linked figures)"
    )


class StructuredRepairStep(BaseModel):
    text: str = Field(description="A single repair step")
    citation: str = Field(
        default="", description="Manual section the step is grounded in, or 'General knowledge'"
    )


class StructuredRepair(BaseModel):
    """Typed form of the repair summary (populated when STRUCTURED_OUTPUT_ENABLED=true)."""

    safety_warnings: list[str] = Field(default_factory=list)
    steps: list[StructuredRepairStep] = Field(default_factory=list)
    general_knowledge_notes: list[str] = Field(default_factory=list)


class DiagnosisResult(FaultPrediction):
    urgency: str
    repair_summary: str
    sources: list[str]
    structured: Optional[StructuredRepair] = Field(
        default=None,
        description="Typed repair summary; present only when structured output is enabled",
    )
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Top-3 manual sections that grounded the repair summary",
    )
    figures: list[FigureRef] = Field(
        default_factory=list,
        description="Manual diagrams matched to this diagnosis (empty when none is confident)",
    )


# ── Field Q&A (open assistant) schemas ────────────────────────────────────────


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Free-text technical question about diesel engines/generators or their repair",
    )


class AskResponse(BaseModel):
    answer: str = Field(description="Grounded, scope-limited assistant answer")
    sources: list[str] = Field(
        default_factory=list,
        description="Manual section titles that grounded the answer (empty for general guidance)",
    )
    figures: list[FigureRef] = Field(
        default_factory=list,
        description="Manual diagrams matched to the question (empty when none is confident)",
    )


# ── Agentic assistant schemas ─────────────────────────────────────────────────


class AgentAskResponse(BaseModel):
    answer: str = Field(description="The agent's final grounded answer")
    sources: list[str] = Field(
        default_factory=list,
        description="Manual section titles surfaced by the tools during the run",
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="Ordered list of tools the model chose to call (the agentic trace)",
    )


# ── Voice I/O schemas ─────────────────────────────────────────────────────────


class TranscriptionResponse(BaseModel):
    text: str = Field(description="Transcript of the uploaded audio (Whisper)")


class SpeakRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Text to synthesize into speech",
    )
    voice: str | None = Field(
        default=None,
        description="Optional TTS voice override (e.g. alloy, echo, nova); defaults to TTS_VOICE",
    )


class VoiceAskResponse(AskResponse):
    """The /ask answer plus the spoken question and (optional) spoken answer."""

    question: str = Field(description="Transcript of the spoken question")
    audio_base64: str | None = Field(
        default=None,
        description="Base64-encoded MP3 of the spoken answer (null if TTS was not requested or failed)",
    )
    audio_format: str = Field(default="mp3", description="Container of audio_base64")


# ── Batch predict schemas ─────────────────────────────────────────────────────


class BatchFeatureVector(BaseModel):
    features: list[list[float]] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="1–100 rows, each with exactly {N_FEATURES} engine sensor features",
    )

    @field_validator("features")
    @classmethod
    def rows_must_be_valid(cls, rows: list[list[float]]) -> list[list[float]]:
        for i, row in enumerate(rows):
            if len(row) != N_FEATURES:
                raise ValueError(f"Row {i} has {len(row)} features; expected {N_FEATURES}")
            if any(not math.isfinite(x) for x in row):
                raise ValueError(f"Row {i} contains non-finite values (inf or nan)")
        return rows


class BatchPredictionResult(BaseModel):
    predictions: list[FaultPrediction]
    count: int
    latency_ms: float


# ── Feedback schemas ──────────────────────────────────────────────────────────


class DiagnosisFeedback(BaseModel):
    rating: Literal[1, -1] = Field(description="1 = helpful, -1 = not helpful")
    comment: str = Field(default="", max_length=500)


class FeedbackRecord(BaseModel):
    request_id: str
    user_id: int
    username: str
    rating: int
    comment: str
    timestamp: str


# ── Active learning schemas ───────────────────────────────────────────────────


class UncertainSample(BaseModel):
    id: str
    timestamp: str
    request_id: str
    predicted_fault: str
    confidence: float
    severity: float
    corrected_label: str | None = None


class LabelCorrection(BaseModel):
    corrected_label: str = Field(description="One of: Normal, Intake, Compression, Fuel")


# ── Async task schemas ────────────────────────────────────────────────────────


class AsyncJobResponse(BaseModel):
    job_id: str
    status: str = "pending"


class JobStatusResponse(BaseModel):
    job_id: str
    status: str = Field(description="pending | done | error")
    result: DiagnosisResult | None = None
    error: str | None = None
