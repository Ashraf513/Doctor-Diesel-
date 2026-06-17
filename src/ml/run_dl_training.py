"""Train MLP and 1D-CNN on the sealed 60-feature splits and update comparison_table.json.

Usage:
    python -m src.ml.run_dl_training
"""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset

from src.data.constants import FAULT_LABEL_MAP, REPO_ROOT
from src.ml.mlp import Fault1DCNN, FaultMLP

MODELS_DIR = Path(__file__).parent / "models"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

N_CLASSES = 4
N_FEATURES_REDUCED = 60


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class FaultDataset(Dataset):
    def __init__(self, X: np.ndarray, y_fault: np.ndarray, y_severity: np.ndarray) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y_fault = torch.from_numpy(y_fault.astype(np.int64))
        self.y_severity = torch.from_numpy(y_severity.astype(np.float32))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y_fault[idx], self.y_severity[idx]


def build_class_weights(y_train: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    weights = 1.0 / (counts + 1e-8)
    return torch.tensor(weights / weights.sum() * N_CLASSES, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


class MultiTaskLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, reg_weight: float = 0.1) -> None:
        super().__init__()
        self.clf_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.reg_loss = nn.MSELoss()
        self.reg_weight = reg_weight

    def forward(self, fault_logits, severity_pred, y_fault, y_severity) -> torch.Tensor:
        clf = self.clf_loss(fault_logits, y_fault)
        fault_mask = y_fault != 0
        if fault_mask.any():
            reg = self.reg_weight * self.reg_loss(severity_pred[fault_mask], y_severity[fault_mask])
        else:
            reg = torch.zeros(1, device=fault_logits.device).squeeze()
        return clf + reg


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train_one_epoch(model, loader, optimizer, loss_fn) -> float:
    model.train()
    total = 0.0
    for X, yf, ys in loader:
        X, yf, ys = X.to(DEVICE), yf.to(DEVICE), ys.to(DEVICE)
        optimizer.zero_grad()
        logits, sev = model(X)
        loss = loss_fn(logits, sev, yf, ys)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def validate(model, loader, loss_fn) -> tuple[float, float]:
    model.eval()
    total, preds, labels = 0.0, [], []
    with torch.no_grad():
        for X, yf, ys in loader:
            X, yf, ys = X.to(DEVICE), yf.to(DEVICE), ys.to(DEVICE)
            logits, sev = model(X)
            total += loss_fn(logits, sev, yf, ys).item()
            preds.extend(logits.argmax(1).cpu().numpy())
            labels.extend(yf.cpu().numpy())
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return total / len(loader), macro_f1


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    checkpoint_path: Path,
    n_epochs: int = 80,
    lr: float = 1e-3,
    patience: int = 15,
) -> None:
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    best_f1, no_improve = 0.0, 0

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        _, val_f1 = validate(model, val_loader, loss_fn)
        scheduler.step()

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 20 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d} | train_loss={train_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if no_improve >= patience:
            print(f"  early stop at epoch {epoch} (best val macro-F1={best_f1:.4f})")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    print(f"  best val macro-F1: {best_f1:.4f}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_model(model: nn.Module, test_loader: DataLoader) -> dict:
    model.eval()
    all_preds, all_true, all_sev_pred, all_sev_true = [], [], [], []
    with torch.no_grad():
        for X, yf, ys in test_loader:
            logits, sev = model(X.to(DEVICE))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_true.extend(yf.numpy())
            all_sev_pred.extend(sev.cpu().numpy())
            all_sev_true.extend(ys.numpy())

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)
    all_sev_pred = np.array(all_sev_pred)
    all_sev_true = np.array(all_sev_true)

    macro_f1 = f1_score(all_true, all_preds, average="macro")
    per_class_f1 = f1_score(all_true, all_preds, average=None)

    # Fault-only severity (same scope as RF/XGBoost in comparison_table.json)
    fault_mask = all_true != 0
    sev_rmse = float(
        np.sqrt(mean_squared_error(all_sev_true[fault_mask], all_sev_pred[fault_mask]))
    )
    sev_mae = float(mean_absolute_error(all_sev_true[fault_mask], all_sev_pred[fault_mask]))

    class_labels = [f"{k}_{v}" for k, v in sorted(FAULT_LABEL_MAP.items())]
    return {
        "macro_f1": round(float(macro_f1), 4),
        "per_class_f1": {
            label: round(float(f1), 4) for label, f1 in zip(class_labels, per_class_f1)
        },
        "severity_rmse_%": round(sev_rmse, 4),
        "severity_mae_%": round(sev_mae, 4),
        "beats_published_baseline": sev_rmse < 0.10,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"Device: {DEVICE}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load sealed splits
    splits_path = PROCESSED_DIR / "splits_60dB.npz"
    if not splits_path.exists():
        raise FileNotFoundError(f"Sealed splits not found: {splits_path}\nRun Phase 1 first.")

    data = np.load(str(splits_path), allow_pickle=True)
    X_train_raw, X_val_raw, X_test_raw = data["X_train"], data["X_val"], data["X_test"]
    yf_train, yf_val, yf_test = data["y_fault_train"], data["y_fault_val"], data["y_fault_test"]
    ys_train, ys_val, ys_test = data["y_sev_train"], data["y_sev_val"], data["y_sev_test"]

    # Apply the sealed pipeline (VarianceThreshold → StandardScaler): 84 → 60 features
    pipeline_path = PROCESSED_DIR / "feature_pipeline.pkl"
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Feature pipeline not found: {pipeline_path}\nRun Phase 1 first.")
    pipeline = joblib.load(pipeline_path)
    X_train = pipeline.transform(X_train_raw).astype(np.float32)
    X_val = pipeline.transform(X_val_raw).astype(np.float32)
    X_test = pipeline.transform(X_test_raw).astype(np.float32)

    n_features = X_train.shape[1]
    print(
        f"Splits loaded: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, features={n_features}"
    )

    class_weights = build_class_weights(yf_train.astype(int)).to(DEVICE)

    train_loader = DataLoader(
        FaultDataset(X_train, yf_train, ys_train), batch_size=64, shuffle=True
    )
    val_loader = DataLoader(FaultDataset(X_val, yf_val, ys_val), batch_size=64)
    test_loader = DataLoader(FaultDataset(X_test, yf_test, ys_test), batch_size=64)

    results: dict[str, dict] = {}

    # --- MLP ---
    print("\n=== Training MLP ===")
    mlp = FaultMLP(n_features=n_features, n_classes=N_CLASSES).to(DEVICE)
    mlp_loss = MultiTaskLoss(class_weights).to(DEVICE)
    train_model(mlp, train_loader, val_loader, mlp_loss, MODELS_DIR / "mlp_best.pt")
    mlp_metrics = evaluate_model(mlp, test_loader)
    results["MLP"] = mlp_metrics
    print(
        f"MLP test macro-F1={mlp_metrics['macro_f1']:.4f}  severity_rmse={mlp_metrics['severity_rmse_%']:.4f}%"
    )

    # --- 1D-CNN ---
    print("\n=== Training 1D-CNN ===")
    cnn = Fault1DCNN(n_classes=N_CLASSES).to(DEVICE)
    cnn_loss = MultiTaskLoss(class_weights).to(DEVICE)
    train_model(cnn, train_loader, val_loader, cnn_loss, MODELS_DIR / "cnn_best.pt")
    cnn_metrics = evaluate_model(cnn, test_loader)
    results["1D-CNN"] = cnn_metrics
    print(
        f"CNN test macro-F1={cnn_metrics['macro_f1']:.4f}  severity_rmse={cnn_metrics['severity_rmse_%']:.4f}%"
    )

    # --- Update comparison_table.json ---
    table_path = MODELS_DIR / "comparison_table.json"
    if table_path.exists():
        with open(table_path) as f:
            table = json.load(f)
    else:
        table = {}

    table.update(results)

    # Preserve existing analysis notes if present
    if "_analysis_notes" not in table:
        table["_analysis_notes"] = (
            "Severity RMSE computed on fault-only rows (fault_type != Normal). "
            "Published baseline (0.10%) evaluates over all rows including Normal (severity=0). "
            "Our fault-only scope is stricter."
        )

    with open(table_path, "w") as f:
        json.dump(table, f, indent=2)

    print(f"\ncomparison_table.json updated at {table_path}")

    # --- Print full comparison ---
    print("\n=== Full Model Comparison (test set) ===")
    print(f"{'Model':<12} {'Macro-F1':>10} {'RMSE %':>10} {'MAE %':>10}")
    print("-" * 44)
    for name, m in table.items():
        if name.startswith("_"):
            continue
        print(
            f"{name:<12} {m['macro_f1']:>10.4f} {m['severity_rmse_%']:>10.4f} {m['severity_mae_%']:>10.4f}"
        )
    print("\nPublished RF baseline RMSE: 0.10% (all-rows scope — see analysis notes)")


if __name__ == "__main__":
    main()
