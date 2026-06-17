"""
Central typed configuration.

A single place that documents and exports every environment variable the service
reads, with types, defaults, and validation, instead of scattered
`os.environ.get(...)` calls. Built on pydantic-settings.

Usage:
    from src.api.config import get_settings
    settings = get_settings()           # cached singleton
    settings.confidence_threshold       # typed float

In FastAPI, inject it as a dependency:
    def endpoint(settings: Settings = Depends(get_settings)): ...

Settings are read from process environment variables (which `main` populates from
`.env` via load_dotenv). Names are case-insensitive, e.g. the field
`jwt_secret_key` is filled from `JWT_SECRET_KEY`.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    # ── Auth / JWT ────────────────────────────────────────────────────────────
    jwt_secret_key: str | None = None
    jwt_algorithm: str = "HS256"
    # Short-lived access token (audit L-1); long sessions use the refresh flow.
    jwt_expire_hours: int = 1
    refresh_expire_days: int = 7

    # ── LLM providers ─────────────────────────────────────────────────────────
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    claude_model: str = "claude-sonnet-4-6"
    openai_model: str = "gpt-4o-mini"

    # ── Retrieval / generation behaviour ──────────────────────────────────────
    rerank_enabled: bool = False
    cohere_api_key: str | None = None
    cohere_rerank_model: str = "rerank-english-v3.0"
    guardrails_strict: bool = False
    # When true, repair summaries are produced via Anthropic forced tool-calling
    # and a typed `structured` object is returned alongside the free-text summary
    # (src/rag/generate.py reads STRUCTURED_OUTPUT_ENABLED directly to stay
    # independent of the api layer).
    structured_output_enabled: bool = False

    # ── Voice I/O (speech-to-text + text-to-speech via OpenAI) ────────────────
    # OFF by default; needs OPENAI_API_KEY too (see src/api/audio.audio_enabled).
    audio_enabled: bool = False
    whisper_model: str = "whisper-1"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"

    # ── Manual figures (diagrams attached to answers) ─────────────────────────
    # Naturally inert until the figure store is built (python -m src.rag.figures);
    # set FIGURES_ENABLED=false to force-disable even when the store exists.
    figures_enabled: bool = True

    # ── Agentic tool-calling entry point (POST /agent/ask) ────────────────────
    # Off by default. When true (and the RAG store + ANTHROPIC_API_KEY are
    # available), the lifespan builds a LangGraph ReAct agent that the LLM drives
    # by choosing tools (search_manual, lookup_fault_repair, diagnose_from_sensors).
    agent_enabled: bool = False

    # ── ML ────────────────────────────────────────────────────────────────────
    confidence_threshold: float = 0.7

    # ── API behaviour ─────────────────────────────────────────────────────────
    rate_limit_enabled: bool = True
    cors_allowed_origins: str = "*"

    # ── Email alerts ──────────────────────────────────────────────────────────
    email_alerts_enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    alert_email_from: str = ""
    alert_email_to: str = ""

    # ── Privacy ───────────────────────────────────────────────────────────────
    redaction_enabled: bool = False

    # ── Observability ─────────────────────────────────────────────────────────
    langsmith_api_key: str | None = None

    @property
    def cors_origins_list(self) -> list[str]:
        """CORS origins as a clean list (CORS_ALLOWED_ORIGINS is comma-separated)."""
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def alert_recipients(self) -> list[str]:
        return [e.strip() for e in self.alert_email_to.split(",") if e.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings singleton (read once from the environment)."""
    return Settings()
