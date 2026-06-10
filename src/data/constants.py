from pathlib import Path

REPO_ROOT: Path = Path(__file__).parent.parent.parent

# Raw feature count before VarianceThreshold (includes 24 constant F_k columns).
N_FEATURES: int = 84
# Informative feature count after VarianceThreshold drops 24 zero-variance F_k columns.
N_FEATURES_REDUCED: int = 60

PRIMARY_NOISE_LEVEL: str = "60dB"

# Column names in data/csv/ training files — match DATA_CONTRACT.md.
FAULT_COL: str = "Fault_type"
SEVERITY_COL: str = "Severity"

# Maps integer fault_type values (as stored in Fault_type column) to human-readable names.
# Source: DATA_CONTRACT.md — 0=Normal, 1=Intake, 2=Compression, 3=Fuel
FAULT_LABEL_MAP: dict[str, str] = {
    "0": "Normal",
    "1": "Intake",
    "2": "Compression",
    "3": "Fuel",
}
