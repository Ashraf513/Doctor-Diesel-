from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

MODELS_DIR = Path(__file__).parent / "models"


def train_rf_classifier(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Balanced Random Forest for 4-class fault diagnosis."""
    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    return clf


def train_rf_regressor(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestRegressor:
    """Random Forest for fault severity regression.
    Pass only fault rows (fault_type != Normal) — Normal has severity=0 by definition
    and mixing bimodal distribution degrades RMSE.
    """
    reg = RandomForestRegressor(
        n_estimators=300,
        n_jobs=-1,
        random_state=42,
    )
    reg.fit(X_train, y_train)
    return reg


def compute_sample_weights(y_train: np.ndarray) -> np.ndarray:
    """Inverse-frequency per-sample weights for imbalanced classification."""
    class_counts = np.bincount(y_train)
    total = len(y_train)
    weight_per_class = total / (len(class_counts) * class_counts)
    return weight_per_class[y_train]


def train_xgb_classifier(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    """XGBoost multi-class classifier with balanced sample weights."""
    sample_weights = compute_sample_weights(y_train)
    n_classes = len(np.unique(y_train))
    clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=n_classes,
        n_jobs=-1,
        random_state=42,
        eval_metric="mlogloss",
        verbosity=0,
    )
    clf.fit(X_train, y_train, sample_weight=sample_weights)
    return clf


def train_xgb_regressor(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBRegressor:
    """XGBoost regressor for severity prediction."""
    reg = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    )
    reg.fit(X_train, y_train)
    return reg


def save_model(model, filename: str) -> Path:
    """Persist a trained model to the models directory."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODELS_DIR / filename
    joblib.dump(model, output_path)
    return output_path


def load_model(filename: str):
    """Load a model from the models directory."""
    return joblib.load(MODELS_DIR / filename)
