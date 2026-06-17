"""
Phase 2 runner — train RF + XGBoost classifiers and regressors.

Loads the sealed splits from data/processed/splits_<noise>.npz, trains four
models, evaluates on the validation fold, and saves serialised artifacts
to src/ml/models/ with the exact filenames expected by predict.py.

Run from project root:
    python -m src.ml.run_training
    python -m src.ml.run_training --noise 60dB --skip-rf

Outputs (all in src/ml/models/):
    rf_classifier.pkl    rf_regressor.pkl
    xgb_classifier.pkl   xgb_regressor.pkl
    comparison_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from src.data.constants import FAULT_LABEL_MAP, PRIMARY_NOISE_LEVEL, REPO_ROOT
from src.ml.train import (
    save_model,
    train_rf_classifier,
    train_rf_regressor,
    train_xgb_classifier,
    train_xgb_regressor,
)

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = Path(__file__).parent / "models"
PUBLISHED_RMSE = 0.10  # MDPI Machines 2023 baseline


def load_splits(noise_level: str) -> dict:
    """Load raw splits from NPZ and apply the fitted pipeline.
    NPZ contains raw 84-feature arrays; pipeline transforms to 60 informative features.
    """
    npz_path = PROCESSED_DIR / f"splits_{noise_level}.npz"
    pipeline_path = PROCESSED_DIR / "feature_pipeline.pkl"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Splits not found at {npz_path}. Run: python -m src.data.make_splits first."
        )
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Pipeline not found at {pipeline_path}. Run: python -m src.data.make_splits first."
        )
    data = np.load(str(npz_path), allow_pickle=True)
    pipeline = joblib.load(str(pipeline_path))

    result = {k: data[k] for k in data.files}
    # Apply pipeline to raw feature arrays (pipeline was fit on train only)
    result["X_train"] = pipeline.transform(result["X_train"])
    result["X_val"] = pipeline.transform(result["X_val"])
    result["X_test"] = pipeline.transform(result["X_test"])
    return result


def _test_metrics(name: str, clf, reg, splits: dict, classes: list) -> dict:
    X_test = splits["X_test"]
    yf_test = splits["y_fault_test"]
    ys_test = splits["y_sev_test"]

    yf_pred = clf.predict(X_test)
    macro_f1 = f1_score(yf_test, yf_pred, average="macro")
    per_class = f1_score(yf_test, yf_pred, average=None)

    # Evaluate regressor on fault-only rows (matches published baseline scope;
    # Normal severity=0 is returned by predict_fault without calling the regressor)
    fault_mask = yf_test != 0
    ys_pred_fault = reg.predict(X_test[fault_mask])
    rmse = float(np.sqrt(mean_squared_error(ys_test[fault_mask], ys_pred_fault)))
    mae = float(mean_absolute_error(ys_test[fault_mask], ys_pred_fault))

    print(f"\n=== {name} — Test Metrics ===")
    print(f"  Macro-F1 : {macro_f1:.4f}")
    for cls, f1 in zip(classes, per_class):
        print(f"    {cls:<15}: F1={f1:.4f}")
    print(f"  Severity RMSE: {rmse:.4f} %  (baseline={PUBLISHED_RMSE} %)")
    print(f"  Severity MAE : {mae:.4f} %")
    print("\nConfusion matrix (test):")
    cm = confusion_matrix(yf_test, yf_pred)
    print(cm)

    return {
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {
            f"{c}_{FAULT_LABEL_MAP.get(c, c)}": round(float(f), 4)
            for c, f in zip(classes, per_class)
        },
        "severity_rmse_%": round(rmse, 4),
        "severity_mae_%": round(mae, 4),
        "rmse_scope": "fault-only rows",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Phase 2 models (RF + XGBoost)")
    ap.add_argument("--noise", default=PRIMARY_NOISE_LEVEL)
    ap.add_argument("--skip-rf", action="store_true", help="skip RF (faster iteration)")
    args = ap.parse_args()

    splits = load_splits(args.noise)
    X_train = splits["X_train"]
    yf_train = splits["y_fault_train"]
    ys_train = splits["y_sev_train"]
    X_val = splits["X_val"]
    yf_val = splits["y_fault_val"]
    ys_val = splits["y_sev_val"]
    classes = [str(c) for c in splits["classes"]]

    print(
        f"Loaded splits — train shape: {X_train.shape}  val shape: {X_val.shape}  classes: {classes}"
    )

    comparison: dict[str, dict] = {}

    # Train regressors on fault-only rows (exclude Normal, which always has severity=0).
    # Mixing Normal (severity=0) with fault rows creates a bimodal regression target
    # that inflates RMSE. In inference, predict_fault returns 0.0 for Normal directly.
    fault_mask_train = yf_train != 0
    fault_mask_val = yf_val != 0
    X_train_fault = X_train[fault_mask_train]
    ys_train_fault = ys_train[fault_mask_train]
    X_val_fault = X_val[fault_mask_val]
    ys_val_fault = ys_val[fault_mask_val]
    print(
        f"Regressor training on fault-only rows: {X_train_fault.shape[0]} train / {X_val_fault.shape[0]} val"
    )

    # --- Random Forest ----------------------------------------------------------
    if not args.skip_rf:
        print("\nTraining RF classifier ...")
        rf_clf = train_rf_classifier(X_train, yf_train)
        save_model(rf_clf, "rf_classifier.pkl")

        print("Training RF regressor (fault rows only) ...")
        rf_reg = train_rf_regressor(X_train_fault, ys_train_fault)
        save_model(rf_reg, "rf_regressor.pkl")

        comparison["RandomForest"] = _test_metrics("RandomForest", rf_clf, rf_reg, splits, classes)
    else:
        print("Skipping RF (--skip-rf)")

    # --- XGBoost ----------------------------------------------------------------
    print("\nTraining XGBoost classifier (with val early stopping) ...")
    xgb_clf = train_xgb_classifier(X_train, yf_train, X_val=X_val, y_val=yf_val)
    save_model(xgb_clf, "xgb_classifier.pkl")

    print("Training XGBoost regressor (fault rows only, with val early stopping) ...")
    xgb_reg = train_xgb_regressor(
        X_train_fault, ys_train_fault, X_val=X_val_fault, y_val=ys_val_fault
    )
    save_model(xgb_reg, "xgb_regressor.pkl")

    comparison["XGBoost"] = _test_metrics("XGBoost", xgb_clf, xgb_reg, splits, classes)

    # --- Comparison table -------------------------------------------------------
    # Preserve any existing _analysis_notes (e.g. RMSE gap explanation) so
    # re-running training doesn't silently drop manually written documentation.
    table_path = MODELS_DIR / "comparison_table.json"
    if table_path.exists():
        with open(table_path) as f:
            existing = json.load(f)
        if "_analysis_notes" in existing:
            comparison["_analysis_notes"] = existing["_analysis_notes"]
    with open(table_path, "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\nComparison table saved: {table_path}")
    print("\n=== Phase 2 summary (RMSE = fault-only rows; baseline 0.10% = all-rows scope) ===")
    for model_name, m in comparison.items():
        if model_name.startswith("_"):
            continue
        print(f"  {model_name:<15} macro-F1={m['macro_f1']:.4f}  RMSE={m['severity_rmse_%']:.4f}%")
    print("\nPhase 2 DONE. Run pdm-ml-evaluator to gate-check before Phase 3.")


if __name__ == "__main__":
    main()
