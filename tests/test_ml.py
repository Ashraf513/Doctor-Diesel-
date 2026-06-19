"""Unit tests for src/ml/predict.py — mock pipeline + model to avoid loading disk artifacts."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.data.constants import FAULT_LABEL_MAP, N_FEATURES
from src.ml.predict import predict_fault


def _make_mock_artifacts(fault_idx: int = 2, confidence: float = 0.97, severity: float = 22.5):
    """Return (pipeline, clf, reg, encoder) mocks for a given prediction scenario."""
    pipeline = MagicMock()
    pipeline.transform.side_effect = lambda x: x  # identity

    clf = MagicMock()
    clf.predict.return_value = np.array([fault_idx])
    proba = np.zeros((1, 4))
    proba[0, fault_idx] = confidence
    clf.predict_proba.return_value = proba

    reg = MagicMock()
    reg.predict.return_value = np.array([severity])

    encoder = MagicMock()
    # encoder.inverse_transform([fault_idx]) should return the original integer label
    encoder.inverse_transform.side_effect = lambda x: np.array([x[0]])

    return pipeline, clf, reg, encoder


def test_predict_fault_returns_required_keys():
    pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=2)
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    result = predict_fault(raw, pipeline, clf, reg, encoder)
    assert {"fault_type", "confidence", "severity"} == set(result.keys())


def test_predict_fault_normal_short_circuits_regressor():
    """For Normal (fault_idx=0), regressor must NOT be called; severity=0.0."""
    pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=0, severity=99.0)
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    result = predict_fault(raw, pipeline, clf, reg, encoder)
    assert result["fault_type"] == "Normal"
    assert result["severity"] == 0.0
    reg.predict.assert_not_called()


def test_predict_fault_compression_calls_regressor():
    pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=2, severity=22.5)
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    result = predict_fault(raw, pipeline, clf, reg, encoder)
    assert result["fault_type"] == "Compression"
    assert result["severity"] == pytest.approx(22.5, abs=0.001)
    reg.predict.assert_called_once()


def test_predict_fault_confidence_is_clamped_to_4dp():
    pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=1, confidence=0.987654321)
    raw = np.zeros(N_FEATURES, dtype=np.float32)
    result = predict_fault(raw, pipeline, clf, reg, encoder)
    assert result["confidence"] == pytest.approx(0.9877, abs=1e-4)


def test_predict_fault_maps_all_label_indices():
    """Every FAULT_LABEL_MAP index should produce a human-readable fault_type."""
    for idx_str, name in FAULT_LABEL_MAP.items():
        idx = int(idx_str)
        pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=idx, severity=10.0)
        raw = np.zeros(N_FEATURES, dtype=np.float32)
        result = predict_fault(raw, pipeline, clf, reg, encoder)
        assert (
            result["fault_type"] == name
        ), f"idx {idx} → expected '{name}', got '{result['fault_type']}'"


def test_predict_fault_input_is_reshaped():
    """predict_fault must accept a 1-D vector and reshape it internally."""
    pipeline, clf, reg, encoder = _make_mock_artifacts(fault_idx=3)
    raw = np.ones(N_FEATURES, dtype=np.float32)  # 1-D
    predict_fault(raw, pipeline, clf, reg, encoder)
    # pipeline.transform should have been called with a (1, N_FEATURES) array
    call_arg = pipeline.transform.call_args[0][0]
    assert call_arg.shape == (1, N_FEATURES)


# ── Batch inference ────────────────────────────────────────────────────────────


def test_predict_fault_batch_matches_per_row_and_short_circuits_normal():
    """Vectorized batch: one transform/predict pass, Normal severity forced to 0.0
    (regressor output discarded), other rows keep the regressor severity."""
    from src.ml.predict import predict_fault_batch

    pipeline = MagicMock()
    pipeline.transform.side_effect = lambda x: x  # identity

    clf = MagicMock()
    # Row 0 → class 0 (Normal), row 1 → class 2 (Compression), row 2 → class 1 (Fuel).
    proba = np.array(
        [
            [0.90, 0.05, 0.03, 0.02],
            [0.10, 0.10, 0.70, 0.10],
            [0.20, 0.60, 0.10, 0.10],
        ]
    )
    clf.predict_proba.return_value = proba

    reg = MagicMock()
    reg.predict.return_value = np.array([99.0, 22.5, 8.0])  # row-0 value must be discarded

    encoder = MagicMock()
    encoder.inverse_transform.side_effect = lambda idxs: np.array(idxs)

    rows = np.zeros((3, N_FEATURES), dtype=np.float32)
    out = predict_fault_batch(rows, pipeline, clf, reg, encoder)

    assert len(out) == 3
    # One vectorized pass — not three.
    assert pipeline.transform.call_count == 1
    assert reg.predict.call_count == 1
    # Normal row: severity zeroed, regressor's 99.0 discarded.
    assert out[0]["fault_type"] == "Normal"
    assert out[0]["severity"] == 0.0
    assert out[0]["confidence"] == pytest.approx(0.90, abs=1e-4)
    # Fault rows keep their regressor severity and mapped names.
    assert out[1]["fault_type"] == FAULT_LABEL_MAP["2"]
    assert out[1]["severity"] == pytest.approx(22.5, abs=1e-3)
    assert out[2]["fault_type"] == FAULT_LABEL_MAP["1"]
    assert out[2]["severity"] == pytest.approx(8.0, abs=1e-3)
