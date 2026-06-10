from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def extract_features_and_targets(
    df: pd.DataFrame,
    fault_col: str,
    severity_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Split DataFrame into feature matrix X and the two target arrays."""
    feature_cols = [c for c in df.columns if c not in [fault_col, severity_col]]
    X = df[feature_cols].values.astype(np.float32)
    y_fault = df[fault_col].values
    y_severity = df[severity_col].values.astype(np.float32)
    return X, y_fault, y_severity, feature_cols


def build_feature_pipeline(use_pca: bool = False, pca_variance: float = 0.95) -> Pipeline:
    """Drop zero-variance columns (F_k1..24), then StandardScaler + optional PCA.
    Must be fit on training data only."""
    steps: list = [
        ("vt", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
    ]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
    return Pipeline(steps)


def save_pipeline(pipeline: Pipeline, output_path: str) -> None:
    """Persist a fitted pipeline to disk."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)


def load_pipeline(pipeline_path: str) -> Pipeline:
    """Load a previously fitted pipeline from disk."""
    return joblib.load(pipeline_path)
