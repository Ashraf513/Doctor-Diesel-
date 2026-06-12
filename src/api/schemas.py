import math

from pydantic import BaseModel, Field, field_validator

from src.data.constants import N_FEATURES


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


class RetrievedChunk(BaseModel):
    section_title: str = Field(description="Manual section heading")
    excerpt: str = Field(description="First ~400 chars of the retrieved section text")
    score: float = Field(description="Cosine similarity score (0–1, higher = more relevant)")
    source: str = Field(description="Document the chunk was retrieved from")


class DiagnosisResult(FaultPrediction):
    urgency: str
    repair_summary: str
    sources: list[str]
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Top-3 manual sections that grounded the repair summary",
    )
