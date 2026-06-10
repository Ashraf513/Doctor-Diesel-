from pathlib import Path

REPO_ROOT: Path = Path(__file__).parent.parent.parent
N_FEATURES: int = 84
PRIMARY_NOISE_LEVEL: str = "60dB"

# Maps integer fault_type values (as stored in Fault_type column) to human-readable names.
# Source: DATA_CONTRACT.md — 0=Normal, 1=Intake, 2=Compression, 3=Fuel
FAULT_LABEL_MAP: dict[str, str] = {
    "0": "Normal",
    "1": "Intake",
    "2": "Compression",
    "3": "Fuel",
}
