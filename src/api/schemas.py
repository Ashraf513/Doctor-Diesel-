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


class DiagnosisResult(FaultPrediction):
    urgency: str
    repair_summary: str
    sources: list[str]
