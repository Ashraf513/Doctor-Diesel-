import numpy as np
import pandas as pd
import pytest

from src.data.constants import FAULT_LABEL_MAP, N_FEATURES
from src.data.load import select_noise_level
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


def test_class_proportions_keys_are_human_readable():
    df = make_sample_dataframe(200)
    X, y_fault, y_severity, _ = extract_features_and_targets(df, "Fault_type", "Severity")
    y_enc, encoder = encode_fault_labels(y_fault)
    props = class_proportions(y_enc, encoder)
    for key in props:
        assert key in FAULT_LABEL_MAP.values(), f"key '{key}' is not a human-readable fault name"


def test_select_noise_level_raises_on_missing():
    datasets = {"Features_2500RPM_60dB_full": pd.DataFrame()}
    with pytest.raises(KeyError, match="30dB"):
        select_noise_level(datasets, "30dB")


def test_extract_features_missing_target_column():
    df = make_sample_dataframe(50)
    df = df.drop(columns=["Severity"])
    with pytest.raises(KeyError):
        extract_features_and_targets(df, "Fault_type", "Severity")


def test_pipeline_drops_zero_variance_columns():
    df = make_sample_dataframe(200)
    # Inject 5 constant (zero-variance) columns like the real F_k columns
    for i in range(5):
        df[f"const_{i}"] = 0.5
    X = df[[c for c in df.columns if c not in ("Fault_type", "Severity")]].values.astype("float32")
    pipeline = build_feature_pipeline()
    X_tr = X[:140]
    pipeline.fit(X_tr)
    X_out = pipeline.transform(X)
    assert X_out.shape[1] == X.shape[1] - 5
