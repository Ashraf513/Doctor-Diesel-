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

# Human-readable feature names for the 84 raw columns (order matches DATA_CONTRACT.md).
# Groups: 6 pressure stats (Mp), 24 harmonic constant amplitudes (F_k),
#         24 harmonic amplitudes (A_k), 24 harmonic phases (P_k), plus 4 metadata cols.
# The first 84 match the raw CSV column order; the pipeline drops the 24 zero-variance
# F_k columns, leaving 60 informative features at inference time.
FEATURE_NAMES: list[str] = (
    [f"Mp_{i}" for i in range(1, 7)]          # 6 pressure mean/std stats
    + [f"F_k{i}" for i in range(1, 25)]       # 24 constant harmonic amplitudes (dropped by pipeline)
    + [f"A_k{i}" for i in range(1, 25)]       # 24 harmonic amplitudes
    + [f"P_k{i}" for i in range(1, 25)]       # 24 harmonic phases
)
