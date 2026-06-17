from unittest.mock import MagicMock, patch

import numpy as np

from src.data.constants import N_FEATURES
from src.integration.diagnose import determine_urgency

# ── determine_urgency unit tests ────────────────────────────────────────────


def test_high_severity_is_urgent():
    assert determine_urgency(40.0, "Normal") == "HIGH"


def test_compression_fault_above_floor_is_high():
    assert determine_urgency(15.0, "Compression") == "HIGH"


def test_fuel_fault_above_floor_is_high():
    assert determine_urgency(15.0, "Fuel") == "HIGH"


def test_compression_fault_below_floor_is_not_high():
    # Severity below the risk-fault floor — falls through to normal thresholds.
    assert determine_urgency(5.0, "Compression") == "LOW"


def test_fuel_fault_below_floor_is_not_high():
    assert determine_urgency(5.0, "Fuel") == "LOW"


def test_medium_severity_intake_is_medium():
    assert determine_urgency(20.0, "Intake") == "MEDIUM"


def test_low_severity_intake_is_low():
    assert determine_urgency(5.0, "Intake") == "LOW"


# ── diagnose() integration tests (fully mocked — no disk artifacts) ─────────


def _mock_predict_fault(fault_type: str, severity: float):
    return {"fault_type": fault_type, "confidence": 0.95, "severity": severity}


def test_diagnose_normal_short_circuits_rag():
    """Normal prediction must return urgency NONE without touching RAG."""
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    artifacts = {
        "pipeline": MagicMock(),
        "clf": MagicMock(),
        "reg": MagicMock(),
        "encoder": MagicMock(),
    }
    with patch(
        "src.integration.diagnose.predict_fault",
        return_value=_mock_predict_fault("Normal", 0.0),
    ):
        from src.integration.diagnose import diagnose

        result = diagnose(raw, artifacts=artifacts)

    assert result["fault_type"] == "Normal"
    assert result["urgency"] == "NONE"
    assert result["sources"] == []
    assert "normally" in result["repair_summary"].lower()


def test_diagnose_returns_all_required_keys():
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    artifacts = {
        "pipeline": MagicMock(),
        "clf": MagicMock(),
        "reg": MagicMock(),
        "encoder": MagicMock(),
    }
    with patch(
        "src.integration.diagnose.predict_fault", return_value=_mock_predict_fault("Normal", 0.0)
    ):
        from src.integration.diagnose import diagnose

        result = diagnose(raw, artifacts=artifacts)
    assert {
        "fault_type",
        "confidence",
        "severity",
        "urgency",
        "repair_summary",
        "sources",
        "retrieved_chunks",
    } == set(result.keys())


def test_diagnose_fault_without_rag_store_returns_placeholder():
    """When RAG store dir doesn't exist, diagnose returns a placeholder repair_summary."""
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    artifacts = {
        "pipeline": MagicMock(),
        "clf": MagicMock(),
        "reg": MagicMock(),
        "encoder": MagicMock(),
    }
    with patch(
        "src.integration.diagnose.predict_fault", return_value=_mock_predict_fault("Fuel", 20.0)
    ):
        with patch("src.integration.diagnose.Path") as mock_path:
            mock_path.return_value.exists.return_value = False
            from src.integration.diagnose import diagnose

            result = diagnose(raw, artifacts=artifacts)
    assert result["urgency"] == "HIGH"
    assert "RAG store not built" in result["repair_summary"]
    assert result["sources"] == []
