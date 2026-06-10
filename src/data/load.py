from pathlib import Path

import pandas as pd


def load_noise_level_csv(csv_path: str) -> pd.DataFrame:
    """Load a single noise-level CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    return pd.read_csv(path)


def load_all_noise_levels(csv_dir: str) -> dict[str, pd.DataFrame]:
    """Load all noise-level CSVs keyed by filename stem."""
    csv_dir_path = Path(csv_dir)
    csv_files = sorted(csv_dir_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")
    return {path.stem: pd.read_csv(path) for path in csv_files}


def select_noise_level(datasets: dict[str, pd.DataFrame], db_level: str) -> pd.DataFrame:
    """Return the dataset matching a given dB level (e.g. '60dB')."""
    key = next((k for k in datasets if db_level in k), None)
    if key is None:
        raise KeyError(
            f"No dataset for noise level '{db_level}'. Available: {list(datasets.keys())}"
        )
    return datasets[key]
