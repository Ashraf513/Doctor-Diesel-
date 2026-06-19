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

# Human-readable names for the 84 raw feature columns, in the exact CSV column
# order documented in DATA_CONTRACT.md (Input Schema). Groups, in order:
#   Mp_1..6  — max cylinder pressure, per cylinder      (positions 0–5)
#   mu_1..6  — mean cylinder pressure, per cylinder      (positions 6–11)
#   F_k1..24 — harmonic frequencies; CONSTANT at 2500 RPM, dropped by the pipeline (positions 12–35)
#   A_k1..24 — harmonic amplitudes                       (positions 36–59)
#   P_k1..24 — harmonic phases                           (positions 60–83)
FEATURE_NAMES: list[str] = (
    [f"Mp_{i}" for i in range(1, 7)]  # 6 max cylinder-pressure stats
    + [f"mu_{i}" for i in range(1, 7)]  # 6 mean cylinder-pressure stats
    + [f"F_k{i}" for i in range(1, 25)]  # 24 constant harmonic frequencies (dropped by pipeline)
    + [f"A_k{i}" for i in range(1, 25)]  # 24 harmonic amplitudes
    + [f"P_k{i}" for i in range(1, 25)]  # 24 harmonic phases
)

# Names of the 60 informative features that survive VarianceThreshold, in the order
# the fitted pipeline emits them (the constant F_k block is removed). This — NOT
# FEATURE_NAMES[:60] — is the correct label set for anything computed on the
# transformed feature space, e.g. SHAP contributions from /predict/{id}/explain.
FEATURE_NAMES_REDUCED: list[str] = [n for n in FEATURE_NAMES if not n.startswith("F_k")]
