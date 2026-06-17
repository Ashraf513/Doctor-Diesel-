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
