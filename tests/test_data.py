import numpy as np
import pandas as pd
import pytest

from src.data.constants import N_FEATURES
from src.data.preprocess import build_feature_pipeline, extract_features_and_targets
from src.data.splits import class_proportions, encode_fault_labels, make_stratified_splits


def make_sample_dataframe(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {f"f{i}": rng.normal(size=n) for i in range(N_FEATURES)}
    data["Fault_type"] = np.tile([0, 1, 2, 3], n // 4 + 1)[:n]
    data["Severity"] = rng.uniform(0, 50, size=n)
    return pd.DataFrame(data)


def test_extract_features_returns_correct_shapes():
    df = make_sample_dataframe(200)
    X, y_fault, y_severity, cols = extract_features_and_targets(df, "Fault_type", "Severity")
    assert X.shape == (200, N_FEATURES)
    assert len(y_fault) == 200
    assert len(y_severity) == 200
    assert len(cols) == N_FEATURES


def test_pipeline_not_fit_on_test_data():
    df = make_sample_dataframe(200)
    X, y_fault, y_severity, _ = extract_features_and_targets(df, "Fault_type", "Severity")
    y_enc, _ = encode_fault_labels(y_fault)
    X_train, _, X_test, yf_train, *_ = make_stratified_splits(X, y_enc, y_severity)

    pipeline = build_feature_pipeline()
    pipeline.fit(X_train)
    X_test_t = pipeline.transform(X_test)
    assert X_test_t.shape[1] == X_train.shape[1]


def test_stratified_splits_all_classes_present():
    df = make_sample_dataframe(400)
    X, y_fault, y_severity, _ = extract_features_and_targets(df, "Fault_type", "Severity")
    y_enc, encoder = encode_fault_labels(y_fault)
    splits = make_stratified_splits(X, y_enc, y_severity)
    for arr in [splits[3], splits[4], splits[5]]:
        assert len(np.unique(arr)) == 4


def test_class_proportions_sums_to_one():
    df = make_sample_dataframe(200)
    X, y_fault, y_severity, _ = extract_features_and_targets(df, "Fault_type", "Severity")
    y_enc, encoder = encode_fault_labels(y_fault)
    props = class_proportions(y_enc, encoder)
    assert abs(sum(props.values()) - 1.0) < 1e-6
