"""
One-shot script to patch all three Colab notebooks for local Jupyter use.
Run from the project root:
    python notebooks/patch_notebooks_local.py
"""
import json
import re
from pathlib import Path

NB_DIR = Path(__file__).parent
REPO_ROOT = NB_DIR.parent
OUTPUTS_DIR = NB_DIR / "outputs"

# ── helpers ──────────────────────────────────────────────────────────────────

def load_nb(name):
    return json.loads((NB_DIR / name).read_text(encoding="utf-8"))

def save_nb(nb, name):
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  saved {name}")

def src(cell):
    return "".join(cell["source"])

def set_src(cell, text):
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        pass  # last line without newline is fine
    cell["source"] = lines

def find_cell(nb, fragment):
    for i, c in enumerate(nb["cells"]):
        if fragment in src(c):
            return i, c
    return None, None

# ── NOTEBOOK 01 ── EDA ────────────────────────────────────────────────────────

def patch_01():
    nb = load_nb("01_eda.ipynb")

    # Cell: DATA_DIR
    i, cell = find_cell(nb, "DATA_DIR = '/content/data'")
    assert cell, "DATA_DIR cell not found in 01"
    set_src(cell, """\
from pathlib import Path
import os

# Resolve project root regardless of where Jupyter is launched from
_here = Path.cwd()
REPO_ROOT = _here if (_here / "data").exists() else _here.parent
DATA_DIR = str(REPO_ROOT / "data" / "csv")
OUTPUTS_DIR = str(REPO_ROOT / "notebooks" / "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_all_csv_files(data_dir: str) -> dict:
    \"\"\"Load every CSV in data_dir, keyed by filename stem.\"\"\"
    paths = sorted(Path(data_dir).glob('*.csv'))
    if not paths:
        raise FileNotFoundError(f'No CSV files found in {data_dir}')
    result = {}
    for p in paths:
        df = pd.read_csv(p)
        result[p.stem] = df
        print(f'  {p.stem}: {df.shape[0]:,} rows x {df.shape[1]} cols')
    return result


print('Loading datasets...')
all_datasets = load_all_csv_files(DATA_DIR)
print(f'\\nTotal files loaded: {len(all_datasets)}')
""")

    # Replace all /content/ save paths with OUTPUTS_DIR
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            s = src(cell)
            if "/content/" in s:
                new_s = re.sub(r"'/content/([\w./]+\.png)'", r"os.path.join(OUTPUTS_DIR, '\1')", s)
                new_s = re.sub(r'"/content/([\w./]+\.png)"', r'os.path.join(OUTPUTS_DIR, "\1")', new_s)
                # Also fix /content/class_distribution.png etc as string literals
                new_s = new_s.replace("'/content/class_distribution.png'", "os.path.join(OUTPUTS_DIR, 'class_distribution.png')")
                new_s = new_s.replace("'/content/severity_by_fault.png'", "os.path.join(OUTPUTS_DIR, 'severity_by_fault.png')")
                new_s = new_s.replace("'/content/noise_comparison.png'", "os.path.join(OUTPUTS_DIR, 'noise_comparison.png')")
                new_s = new_s.replace("'/content/feature_correlation.png'", "os.path.join(OUTPUTS_DIR, 'feature_correlation.png')")
                new_s = new_s.replace("'/content/top_features_violin.png'", "os.path.join(OUTPUTS_DIR, 'top_features_violin.png')")
                if new_s != s:
                    set_src(cell, new_s)

    # Remove Colab upload option cells (cells 4,5,6 — all commented-out upload blocks)
    # Keep them but replace with a single "local mode" comment
    for fragment in [
        "OPTION A: Kaggle API",
        "OPTION B: Upload CSV files converted from .mat",
        "OPTION C: Google Drive",
    ]:
        _, cell = find_cell(nb, fragment)
        if cell:
            set_src(cell, "# Data loading options (Colab only) — not needed for local run.\n# Data is already in data/csv/\n")

    save_nb(nb, "01_eda.ipynb")


# ── NOTEBOOK 02 ── CLASSICAL ML ───────────────────────────────────────────────

def patch_02():
    path = NB_DIR / "02_ml_classical.ipynb"
    raw = path.read_bytes().decode("utf-8", errors="replace")
    nb = json.loads(raw)

    # 1. DATA_DIR cell
    i, cell = find_cell(nb, "DATA_DIR = '/content/data'")
    assert cell, "DATA_DIR cell not found in 02"
    set_src(cell, """\
from pathlib import Path
import os

_here = Path.cwd()
REPO_ROOT = _here if (_here / "data").exists() else _here.parent
DATA_DIR = str(REPO_ROOT / "data" / "csv")
ARTIFACTS_DIR = str(REPO_ROOT / "src" / "ml" / "models")
PROCESSED_DIR = str(REPO_ROOT / "data" / "processed")
OUTPUTS_DIR = str(REPO_ROOT / "notebooks" / "outputs")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_csv_files(data_dir: str) -> dict:
    \"\"\"Load all feature CSV files, keyed by filename stem.\"\"\"
    csv_paths = sorted(Path(data_dir).glob('*.csv'))
    if not csv_paths:
        raise FileNotFoundError(f'No CSV files found in {data_dir}')

    datasets = {}
    for path in csv_paths:
        df = pd.read_csv(path)
        datasets[path.stem] = df
        print(f'  {path.stem}: {df.shape[0]} rows x {df.shape[1]} cols')
    return datasets


print('Loading CSV files...')
all_datasets = load_csv_files(DATA_DIR)
print(f'Loaded {len(all_datasets)} file(s)')
""")

    # 2. USE_PREBUILT_SPLITS cell — activate it with local paths
    _, cell = find_cell(nb, "USE_PREBUILT_SPLITS")
    if cell:
        set_src(cell, """\
import numpy as np
import joblib

# Use the pre-built splits and pipeline from data/processed/
USE_PREBUILT_SPLITS = True

npz       = np.load(os.path.join(PROCESSED_DIR, 'splits_60dB.npz'), allow_pickle=True)
X_train   = npz['X_train'];  X_val   = npz['X_val'];  X_test   = npz['X_test']
yf_train  = npz['y_fault_train']; yf_val = npz['y_fault_val']; yf_test = npz['y_fault_test']
ys_train  = npz['y_sev_train'];   ys_val = npz['y_sev_val'];   ys_test = npz['y_sev_test']
feature_pipeline = joblib.load(os.path.join(PROCESSED_DIR, 'feature_pipeline.pkl'))
label_encoder    = joblib.load(os.path.join(PROCESSED_DIR, 'label_encoder.pkl'))

# Pipeline already fitted — transform splits
X_train_t = feature_pipeline.transform(X_train)
X_val_t   = feature_pipeline.transform(X_val)
X_test_t  = feature_pipeline.transform(X_test)

print(f'Pre-built splits: train={len(X_train)} val={len(X_val)} test={len(X_test)}')
print(f'Feature dims after pipeline: {X_train_t.shape[1]}  (84→60 via VarianceThreshold)')
""")

    # 3. Fix all /content/artifacts/ → ARTIFACTS_DIR variable
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            s = src(cell)
            if "/content/" in s:
                new_s = s
                new_s = new_s.replace("'/content/artifacts/", "os.path.join(ARTIFACTS_DIR, '")
                new_s = new_s.replace('"/content/artifacts/', 'os.path.join(ARTIFACTS_DIR, "')
                new_s = new_s.replace("'/content/artifacts'", "ARTIFACTS_DIR")
                new_s = new_s.replace('"/content/artifacts"', 'ARTIFACTS_DIR')
                # png saves
                new_s = re.sub(
                    r"plt\.savefig\('(/content/[^']+\.png)'",
                    lambda m: f"plt.savefig(os.path.join(OUTPUTS_DIR, '{Path(m.group(1)).name}')",
                    new_s,
                )
                new_s = re.sub(
                    r'plt\.savefig\("(/content/[^"]+\.png)"',
                    lambda m: f'plt.savefig(os.path.join(OUTPUTS_DIR, "{Path(m.group(1)).name}")',
                    new_s,
                )
                # fix makedirs
                new_s = new_s.replace("os.makedirs('/content/artifacts', exist_ok=True)", "os.makedirs(ARTIFACTS_DIR, exist_ok=True)")
                if new_s != s:
                    set_src(cell, new_s)

    # 4. Remove Colab download cell (zip + files.download)
    _, cell = find_cell(nb, "files.download")
    if cell:
        set_src(cell, "# Artifacts already saved to ARTIFACTS_DIR — no download needed for local use.\nprint('Models saved to:', ARTIFACTS_DIR)\n")

    # 5. Remove Colab upload option cells
    for fragment in ["OPTION A: Kaggle API", "OPTION B: Upload CSV", "OPTION C: Mount Google Drive"]:
        _, cell = find_cell(nb, fragment)
        if cell:
            set_src(cell, "# Data loading options (Colab only) — not needed for local run.\n")

    save_nb(nb, "02_ml_classical.ipynb")


# ── NOTEBOOK 03 ── DEEP LEARNING ─────────────────────────────────────────────

def patch_03():
    nb = load_nb("03_ml_deep_learning.ipynb")

    # 1. DATA_DIR cell
    i, cell = find_cell(nb, "DATA_DIR = '/content/data'")
    assert cell, "DATA_DIR cell not found in 03"
    set_src(cell, """\
from pathlib import Path
import os

_here = Path.cwd()
REPO_ROOT = _here if (_here / "data").exists() else _here.parent
DATA_DIR = str(REPO_ROOT / "data" / "csv")
ARTIFACTS_DIR = str(REPO_ROOT / "src" / "ml" / "models")
PROCESSED_DIR = str(REPO_ROOT / "data" / "processed")
OUTPUTS_DIR = str(REPO_ROOT / "notebooks" / "outputs")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

PRIMARY_NOISE_LEVEL = '60dB'
FAULT_TYPE_COLUMN = 'Fault_type'
SEVERITY_COLUMN   = 'Severity'


def load_csv_files(data_dir: str) -> dict:
    \"\"\"Load all CSV files keyed by filename stem.\"\"\"
    csv_paths = sorted(Path(data_dir).glob('*.csv'))
    if not csv_paths:
        raise FileNotFoundError(f'No CSV files found in {data_dir}')
    return {p.stem: pd.read_csv(p) for p in csv_paths}


def select_primary_dataset(datasets: dict, noise_level: str) -> pd.DataFrame:
    \"\"\"Return the file matching the chosen noise level.\"\"\"
    key = next((k for k in datasets if noise_level in k), list(datasets.keys())[-1])
    print(f'Primary dataset: {key} | shape: {datasets[key].shape}')
    return datasets[key]


all_datasets = load_csv_files(DATA_DIR)
primary_df   = select_primary_dataset(all_datasets, PRIMARY_NOISE_LEVEL)
""")

    # 2. Fix num_workers=2 → 0 (Windows multiprocessing issue)
    _, cell = find_cell(nb, "num_workers=2")
    if cell:
        set_src(cell, src(cell).replace("num_workers=2", "num_workers=0"))

    # 3. Fix run_training: hardcoded /content/artifacts/mlp_best.pt checkpoint path
    _, cell = find_cell(nb, "/content/artifacts/mlp_best.pt")
    if cell:
        s = src(cell)
        s = s.replace(
            "torch.save(model.state_dict(), '/content/artifacts/mlp_best.pt')",
            "torch.save(model.state_dict(), os.path.join(ARTIFACTS_DIR, 'mlp_best.pt'))"
        )
        s = s.replace(
            "model.load_state_dict(torch.load('/content/artifacts/mlp_best.pt'))",
            "model.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, 'mlp_best.pt'), map_location='cpu'))"
        )
        set_src(cell, s)

    # 4. Fix train-CNN cell: /content/artifacts/cnn_best.pt
    _, cell = find_cell(nb, "/content/artifacts/cnn_best.pt")
    if cell:
        s = src(cell)
        s = s.replace(
            "torch.save(cnn_model.state_dict(), '/content/artifacts/cnn_best.pt')",
            "torch.save(cnn_model.state_dict(), os.path.join(ARTIFACTS_DIR, 'cnn_best.pt'))"
        )
        set_src(cell, s)

    # 5. Fix all remaining /content/ references
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            s = src(cell)
            if "/content/" in s:
                new_s = s
                new_s = new_s.replace("'/content/artifacts/", "os.path.join(ARTIFACTS_DIR, '")
                new_s = new_s.replace('"/content/artifacts/', 'os.path.join(ARTIFACTS_DIR, "')
                new_s = new_s.replace("'/content/artifacts'", "ARTIFACTS_DIR")
                new_s = new_s.replace('"/content/artifacts"', 'ARTIFACTS_DIR')
                new_s = re.sub(
                    r"plt\.savefig\('(/content/[^']+\.png)'",
                    lambda m: f"plt.savefig(os.path.join(OUTPUTS_DIR, '{Path(m.group(1)).name}')",
                    new_s,
                )
                new_s = re.sub(
                    r'plt\.savefig\("(/content/[^"]+\.png)"',
                    lambda m: f'plt.savefig(os.path.join(OUTPUTS_DIR, "{Path(m.group(1)).name}")',
                    new_s,
                )
                new_s = new_s.replace("os.makedirs('/content/artifacts', exist_ok=True)", "os.makedirs(ARTIFACTS_DIR, exist_ok=True)")
                # comparison_table.csv path
                new_s = new_s.replace("'/content/artifacts/comparison_table.csv'", "os.path.join(ARTIFACTS_DIR, 'comparison_table.csv')")
                new_s = new_s.replace('"/content/artifacts/comparison_table.csv"', 'os.path.join(ARTIFACTS_DIR, "comparison_table.csv")')
                if new_s != s:
                    set_src(cell, new_s)

    # 6. Remove Colab upload option cells
    for fragment in ["OPTION A: Kaggle API", "OPTION B: Upload converted", "OPTION C: Mount Google Drive"]:
        _, cell = find_cell(nb, fragment)
        if cell:
            set_src(cell, "# Data loading options (Colab only) — not needed for local run.\n")

    # 7. Remove files.download cell if present
    _, cell = find_cell(nb, "files.download")
    if cell:
        set_src(cell, "# Artifacts already saved to ARTIFACTS_DIR — no download needed.\nprint('DL artifacts saved to:', ARTIFACTS_DIR)\n")

    save_nb(nb, "03_ml_deep_learning.ipynb")


# ── run all ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    OUTPUTS_DIR.mkdir(exist_ok=True)
    print("Patching 01_eda.ipynb ...")
    patch_01()
    print("Patching 02_ml_classical.ipynb ...")
    patch_02()
    print("Patching 03_ml_deep_learning.ipynb ...")
    patch_03()
    print("\nAll notebooks patched for local Jupyter use.")
    print(f"Run:  jupyter notebook  (from project root)")
