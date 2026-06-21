"""
Cross-noise robustness evaluation (the "harder exam").

The models in src/ml/models/ are trained on the CLEAN 60 dB data, where macro-F1
saturates at 1.0 because the in-distribution test rows are near-twins of training
rows. That number is real but uninformative. This script asks the harder question:

    Trained on clean 60 dB data, do the models still work when the signal is noisier?

The four CSVs are the SAME experiments recorded at different signal-to-noise ratios
(verified: the Fault_type/Severity columns are identical row-for-row across files;
only the sensor features change). So we reconstruct the rows that were held out in the
60 dB test split and re-evaluate them at each noise level. Those experiments were never
seen during training at ANY noise level — new experiments AND new noise.

Run from the project root:
    python -m src.ml.eval_robustness

Writes a table to src/ml/models/robustness_table.json and prints it.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.constants import FAULT_LABEL_MAP, REPO_ROOT
from src.data.load import load_all_noise_levels
from src.data.preprocess import extract_features_and_targets

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = Path(__file__).parent / "models"
SEED = 42
TRAIN_NOISE = "60dB"
NOISE_ORDER = ["60dB", "30dB", "15dB", "0dB"]  # cleanest -> noisiest


def reconstruct_test_indices(y_fault: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Recover the row indices that landed in the held-out test split.

    Replays the exact 70/15/15 stratified split from src.data.splits on an index
    array. train_test_split is deterministic given (n_samples, stratify labels,
    random_state), so passing np.arange through the same two splits yields the
    same test rows the models never saw.
    """
    idx = np.arange(len(y_fault))
    idx_train, idx_temp = train_test_split(
        idx, test_size=0.30, stratify=y_fault, random_state=seed
    )
    _, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=y_fault[idx_temp], random_state=seed
    )
    return idx_test


def evaluate_split(clf, reg, X, yf, ys, classes) -> dict:
    """Macro-F1 + per-class F1 for the classifier; severity RMSE/MAE on fault rows."""
    yf_pred = clf.predict(X)
    macro = float(f1_score(yf, yf_pred, average="macro"))
    per_class = f1_score(yf, yf_pred, average=None, labels=range(len(classes)))

    fault_mask = yf != 0  # Normal (0) has severity 0 by definition; scored elsewhere
    if fault_mask.any():
        ys_pred = reg.predict(X[fault_mask])
        rmse = float(np.sqrt(mean_squared_error(ys[fault_mask], ys_pred)))
        mae = float(mean_absolute_error(ys[fault_mask], ys_pred))
    else:
        rmse = mae = float("nan")

    return {
        "macro_f1": round(macro, 4),
        "per_class_f1": {
            f"{c}_{FAULT_LABEL_MAP.get(str(c), c)}": round(float(f), 4)
            for c, f in zip(classes, per_class)
        },
        "severity_rmse_%": round(rmse, 4),
        "severity_mae_%": round(mae, 4),
    }


def main() -> None:
    pipeline = joblib.load(PROCESSED_DIR / "feature_pipeline.pkl")
    encoder = joblib.load(PROCESSED_DIR / "label_encoder.pkl")
    classes = list(encoder.classes_)

    models = {
        "RandomForest": (
            joblib.load(MODELS_DIR / "rf_classifier.pkl"),
            joblib.load(MODELS_DIR / "rf_regressor.pkl"),
        ),
        "XGBoost": (
            joblib.load(MODELS_DIR / "xgb_classifier.pkl"),
            joblib.load(MODELS_DIR / "xgb_regressor.pkl"),
        ),
    }

    datasets = load_all_noise_levels(str(REPO_ROOT / "data" / "csv"))
    by_noise = {next(n for n in NOISE_ORDER if n in stem): df for stem, df in datasets.items()}

    # Use the 60 dB labels to reconstruct the held-out test rows (files are aligned).
    df_ref = by_noise[TRAIN_NOISE]
    _, yf_ref_raw, _, _ = extract_features_and_targets(df_ref, "Fault_type", "Severity")
    yf_ref = encoder.transform(yf_ref_raw)
    test_idx = reconstruct_test_indices(yf_ref)
    print(f"Reconstructed held-out test rows: {len(test_idx)} of {len(yf_ref)}\n")

    report: dict = {
        "_description": (
            "Models trained on clean 60dB data, evaluated on the SAME held-out test "
            "experiments recorded at increasing noise (60->0 dB). 60dB row is the "
            "in-distribution reference; lower dB = harder, unseen noise conditions."
        ),
        "train_noise": TRAIN_NOISE,
        "test_rows": int(len(test_idx)),
        "results": {},
    }

    header = f"{'Model':<13}{'Noise':>7}{'macro-F1':>11}{'Normal-F1':>11}{'Sev RMSE%':>11}"
    print(header)
    print("-" * len(header))

    for model_name, (clf, reg) in models.items():
        report["results"][model_name] = {}
        for noise in NOISE_ORDER:
            df = by_noise[noise]
            X_raw, yf_raw, ys_raw, _ = extract_features_and_targets(df, "Fault_type", "Severity")
            X = pipeline.transform(X_raw[test_idx])
            yf = encoder.transform(yf_raw[test_idx])
            ys = ys_raw[test_idx]
            m = evaluate_split(clf, reg, X, yf, ys, classes)
            report["results"][model_name][noise] = m
            normal_f1 = next(iter(m["per_class_f1"].values()))
            tag = "  (in-distribution)" if noise == TRAIN_NOISE else ""
            print(
                f"{model_name:<13}{noise:>7}{m['macro_f1']:>11.4f}"
                f"{normal_f1:>11.4f}{m['severity_rmse_%']:>11.4f}{tag}"
            )
        print()

    out_path = MODELS_DIR / "robustness_table.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {out_path}")
    print(
        "\nRead it like this: 60dB is the easy in-distribution score (saturates at ~1.0).\n"
        "As noise rises (30 -> 0 dB) the score drops — THAT gap is the honest measure of\n"
        "how well the model generalises beyond near-twin training rows."
    )


if __name__ == "__main__":
    main()
