"""
Phase 1 runner — seal stratified splits + fit & save the preprocessing pipeline.

Run from the project root:
    python -m src.data.make_splits                 # uses PRIMARY_NOISE_LEVEL (60dB)
    python -m src.data.make_splits --noise 30dB --pca

Reads the labeled training CSV (84 features + Fault_type + Severity), makes a
stratified 70/15/15 split on fault type (test set sealed), fits the feature
pipeline on TRAIN ONLY, and persists:
    data/processed/feature_pipeline.pkl fitted VarianceThreshold + StandardScaler (+optional PCA)
    data/processed/label_encoder.pkl    fault-label encoder
    data/processed/splits_<noise>.npz  X/y RAW arrays for train/val/test
    data/processed/splits_manifest.json shapes, class proportions, config
Everything downstream (pdm-ml-engineer) loads these artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(override=True)
except Exception:
    pass

from src.data.constants import FAULT_COL as _DEFAULT_FAULT_COL
from src.data.constants import N_FEATURES, PRIMARY_NOISE_LEVEL, REPO_ROOT
from src.data.constants import SEVERITY_COL as _DEFAULT_SEVERITY_COL
from src.data.load import load_all_noise_levels, select_noise_level
from src.data.preprocess import (
    build_feature_pipeline,
    extract_features_and_targets,
)
from src.data.splits import (
    class_proportions,
    encode_fault_labels,
    make_stratified_splits,
)

FAULT_COL = os.getenv("FAULT_TYPE_COLUMN", _DEFAULT_FAULT_COL)
SEVERITY_COL = os.getenv("SEVERITY_COLUMN", _DEFAULT_SEVERITY_COL)
DATA_DIR = Path(os.getenv("DATA_DIR", str(REPO_ROOT / "data")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(REPO_ROOT / "src" / "ml" / "models")))
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser(description="Seal splits + fit preprocessing pipeline (Phase 1).")
    ap.add_argument(
        "--noise", default=PRIMARY_NOISE_LEVEL, help="dB level, e.g. 60dB (default: primary)"
    )
    ap.add_argument("--pca", action="store_true", help="add PCA (0.95 variance) after scaling")
    ap.add_argument("--csv-dir", default=str(DATA_DIR / "csv"), help="dir of labeled training CSVs")
    args = ap.parse_args()

    csv_dir = Path(args.csv_dir)
    print(f"Loading CSVs from {csv_dir} ...")
    datasets = load_all_noise_levels(str(csv_dir))
    df = select_noise_level(datasets, args.noise)
    print(f"Selected noise level '{args.noise}': {df.shape[0]} rows x {df.shape[1]} cols")

    X, y_fault, y_sev, feature_cols = extract_features_and_targets(df, FAULT_COL, SEVERITY_COL)
    assert X.shape[1] == N_FEATURES, f"expected {N_FEATURES} features, got {X.shape[1]}"

    y_enc, encoder = encode_fault_labels(y_fault)
    X_tr, X_val, X_te, yf_tr, yf_val, yf_te, ys_tr, ys_val, ys_te = make_stratified_splits(
        X, y_enc, y_sev, seed=SEED
    )

    # Fit pipeline on TRAIN ONLY (no leakage). Save raw arrays to NPZ so the
    # pipeline is the single transformation point at both training and inference.
    pipeline = build_feature_pipeline(use_pca=args.pca)
    pipeline.fit(X_tr)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    processed_dir = DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save to the paths predict.py / load_inference_artifacts() expects:
    #   pipeline  → data/processed/feature_pipeline.pkl
    #   encoder   → data/processed/label_encoder.pkl
    pipeline_path = processed_dir / "feature_pipeline.pkl"
    encoder_path = processed_dir / "label_encoder.pkl"
    joblib.dump(pipeline, pipeline_path)
    joblib.dump(encoder, encoder_path)

    # Compute output feature count for the manifest only
    n_features_out = int(pipeline.transform(X_tr[:1]).shape[1])

    # Store RAW (pre-pipeline) arrays so the pipeline is applied once at
    # training/inference time rather than baked into the split file.
    npz_path = processed_dir / f"splits_{args.noise}.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_tr,
        X_val=X_val,
        X_test=X_te,
        y_fault_train=yf_tr,
        y_fault_val=yf_val,
        y_fault_test=yf_te,
        y_sev_train=ys_tr,
        y_sev_val=ys_val,
        y_sev_test=ys_te,
        feature_cols=np.array(feature_cols, dtype=object),
        classes=np.array(encoder.classes_, dtype=object),
    )

    manifest = {
        "noise_level": args.noise,
        "seed": SEED,
        "n_features_in": int(X.shape[1]),
        "n_features_out": n_features_out,
        "pca": bool(args.pca),
        "fault_col": FAULT_COL,
        "severity_col": SEVERITY_COL,
        "label_classes": [str(c) for c in encoder.classes_],
        "split_sizes": {"train": int(len(X_tr)), "val": int(len(X_val)), "test": int(len(X_te))},
        "class_proportions": {
            "train": class_proportions(yf_tr, encoder),
            "val": class_proportions(yf_val, encoder),
            "test": class_proportions(yf_te, encoder),
        },
        "severity_range_train": [float(ys_tr.min()), float(ys_tr.max())],
        "artifacts": {
            "pipeline": str(pipeline_path.resolve().relative_to(REPO_ROOT.resolve())),
            "label_encoder": str(encoder_path.resolve().relative_to(REPO_ROOT.resolve())),
            "splits": str(npz_path.resolve().relative_to(REPO_ROOT.resolve())),
        },
    }
    with open(processed_dir / "splits_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Splits: train={len(X_tr)} val={len(X_val)} test={len(X_te)} "
        f"| features {X.shape[1]} -> {n_features_out} after pipeline (pca={args.pca})"
    )
    print(f"Train class proportions: {manifest['class_proportions']['train']}")
    print(f"Saved: {pipeline_path}, {encoder_path}, {npz_path}")
    print("Phase 1 gate ready. Hand off to pdm-ml-engineer (Phase 2).")


if __name__ == "__main__":
    main()
