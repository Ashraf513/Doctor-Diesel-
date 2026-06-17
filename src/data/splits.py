import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data.constants import FAULT_LABEL_MAP


def encode_fault_labels(y_fault: np.ndarray) -> tuple[np.ndarray, LabelEncoder]:
    """Encode string/integer fault labels to consecutive integers."""
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_fault)
    return y_encoded, encoder


def make_stratified_splits(
    X: np.ndarray,
    y_fault: np.ndarray,
    y_severity: np.ndarray,
    seed: int = 42,
) -> tuple:
    """Stratified 70 / 15 / 15 split on fault type, sealing the test set.

    NPZ output keys (splits_60dB.npz):
        X_train, X_val, X_test          — raw 84-feature arrays (pipeline not applied)
        y_fault_train, y_fault_val, y_fault_test — integer fault labels 0-3
        y_sev_train, y_sev_val, y_sev_test       — float severity 0-50.8%
        feature_cols                    — column name list
        classes                         — integer array [0,1,2,3] (object dtype)
    """
    X_train, X_temp, yf_train, yf_temp, ys_train, ys_temp = train_test_split(
        X,
        y_fault,
        y_severity,
        test_size=0.30,
        stratify=y_fault,
        random_state=seed,
    )
    X_val, X_test, yf_val, yf_test, ys_val, ys_test = train_test_split(
        X_temp,
        yf_temp,
        ys_temp,
        test_size=0.50,
        stratify=yf_temp,
        random_state=seed,
    )
    return (
        X_train,
        X_val,
        X_test,
        yf_train,
        yf_val,
        yf_test,
        ys_train,
        ys_val,
        ys_test,
    )


def class_proportions(y: np.ndarray, encoder: LabelEncoder) -> dict[str, float]:
    """Return class proportions as human-readable class_name -> fraction."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    result = {}
    for i, c in zip(unique, counts):
        raw = str(encoder.classes_[i])
        name = FAULT_LABEL_MAP.get(raw, raw)
        result[name] = round(int(c) / total, 3)
    return result
