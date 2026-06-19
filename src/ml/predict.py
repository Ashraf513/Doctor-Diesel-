"""
ML inference module.

Usage:
    python -m src.ml.predict --row 0
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np

from src.data.constants import FAULT_LABEL_MAP, N_FEATURES, REPO_ROOT
from src.data.preprocess import load_pipeline

MODELS_DIR = Path(__file__).parent / "models"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Supported model names → classifier/regressor file stems.
_MODEL_FILES: dict[str, tuple[str, str]] = {
    "xgboost": ("xgb_classifier.pkl", "xgb_regressor.pkl"),
    "rf": ("rf_classifier.pkl", "rf_regressor.pkl"),
}
_DEFAULT_MODEL = "xgboost"


def _file_md5(path: Path) -> str:
    """Return the first 8 hex chars of a file's MD5 hash, or 'unknown' if missing."""
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:8]
    except FileNotFoundError:
        return "unknown"


def load_inference_artifacts(model_name: str | None = None) -> tuple:
    """Load pipeline, classifier, regressor, label encoder, and version info from disk.

    model_name: "xgboost" (default) or "rf". Falls back to the MODEL_NAME
    environment variable, then to "xgboost".

    Returns: (pipeline, clf, reg, encoder, version_info)
    version_info = {"model_name": str, "clf_hash": str, "reg_hash": str}
    """
    resolved = (model_name or os.environ.get("MODEL_NAME", _DEFAULT_MODEL)).lower()
    if resolved not in _MODEL_FILES:
        raise ValueError(f"Unknown model '{resolved}'. Supported: {list(_MODEL_FILES)}")
    clf_file, reg_file = _MODEL_FILES[resolved]
    pipeline = load_pipeline(str(PROCESSED_DIR / "feature_pipeline.pkl"))
    clf = joblib.load(MODELS_DIR / clf_file)
    reg = joblib.load(MODELS_DIR / reg_file)
    encoder = joblib.load(PROCESSED_DIR / "label_encoder.pkl")
    version_info = {
        "model_name": resolved,
        "clf_hash": _file_md5(MODELS_DIR / clf_file),
        "reg_hash": _file_md5(MODELS_DIR / reg_file),
    }
    return pipeline, clf, reg, encoder, version_info


def predict_fault(
    raw_row: np.ndarray,
    pipeline,
    clf,
    reg,
    encoder,
) -> dict:
    """Transform one raw feature vector → fault type, confidence, severity.

    The severity regressor was trained on fault-only rows.  For Normal
    predictions we short-circuit and return severity=0.0 directly — calling
    the regressor on a Normal row would be out-of-distribution.
    """
    row_2d = raw_row.reshape(1, -1)
    row_transformed = pipeline.transform(row_2d)
    fault_idx = clf.predict(row_transformed)[0]
    confidence = float(clf.predict_proba(row_transformed).max())
    # encoder.inverse_transform returns the original integer label (e.g. 0, 1, 2, 3)
    # Map to human-readable name so diagnose() "Normal" short-circuit works correctly
    raw_label = str(encoder.inverse_transform([fault_idx])[0])
    fault_type = FAULT_LABEL_MAP.get(raw_label, raw_label)

    # Regressor trained on fault rows only; Normal severity is always 0.
    # Clamp to >= 0: severity is a percentage, and the regressor can extrapolate
    # slightly below zero for a low-severity fault. A negative value must never
    # propagate — downstream display/urgency logic treats "0" as "no fault", so an
    # un-clamped negative could mask a genuinely classified fault.
    if fault_type == "Normal":
        severity = 0.0
    else:
        severity = max(0.0, float(reg.predict(row_transformed)[0]))

    return {
        "fault_type": fault_type,
        "confidence": round(confidence, 4),
        "severity": round(severity, 4),
    }


def predict_fault_batch(
    raw_rows: np.ndarray,
    pipeline,
    clf,
    reg,
    encoder,
) -> list[dict]:
    """Vectorized batch inference — one transform/classify/regress pass over all rows.

    Equivalent to calling :func:`predict_fault` per row but ~Nx faster: a single
    ``pipeline.transform`` + ``predict_proba`` + ``reg.predict`` over the whole
    ``(N, F)`` matrix instead of N separate sklearn/xgboost calls. Per-row results
    match :func:`predict_fault`, including the Normal short-circuit — the regressor
    runs on every row for speed, but its output for Normal rows is discarded and
    severity forced to 0.0 (a Normal row is out-of-distribution for the regressor,
    so its value must never be returned).
    """
    rows_2d = np.asarray(raw_rows, dtype=np.float32)
    if rows_2d.ndim == 1:
        rows_2d = rows_2d.reshape(1, -1)

    transformed = pipeline.transform(rows_2d)
    proba = clf.predict_proba(transformed)
    fault_indices = np.asarray(proba).argmax(axis=1)
    confidences = np.asarray(proba).max(axis=1)
    raw_labels = encoder.inverse_transform(fault_indices)
    fault_types = [FAULT_LABEL_MAP.get(str(lbl), str(lbl)) for lbl in raw_labels]
    severities = np.maximum(0.0, np.asarray(reg.predict(transformed), dtype=float))

    results: list[dict] = []
    for i, fault_type in enumerate(fault_types):
        severity = 0.0 if fault_type == "Normal" else float(severities[i])
        results.append(
            {
                "fault_type": fault_type,
                "confidence": round(float(confidences[i]), 4),
                "severity": round(severity, 4),
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict fault from a raw feature vector")
    parser.add_argument(
        "--row", type=int, default=0, help="Row index from data/processed/splits_60dB.npz test set"
    )
    args = parser.parse_args()

    pipeline, clf, reg, encoder, version_info = load_inference_artifacts()

    npz_path = PROCESSED_DIR / "splits_60dB.npz"
    if npz_path.exists():
        data = np.load(str(npz_path), allow_pickle=True)
        X_test = data["X_test"]
        row_idx = min(args.row, len(X_test) - 1)
        raw_row = X_test[row_idx].astype(np.float32)
        print(f"Using row {row_idx} from {npz_path} (test set size: {len(X_test)})")
    else:
        print(f"Test splits not found at {npz_path} — using zero vector. Run make_splits first.")
        raw_row = np.zeros(N_FEATURES, dtype=np.float32)

    result = predict_fault(raw_row, pipeline, clf, reg, encoder)
    print(json.dumps(result, indent=2))
