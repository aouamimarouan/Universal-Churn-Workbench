"""Phase 1: Pull the Bank Customer Churn dataset via kagglehub into data/raw/.

Works identically in Google Colab and on your Local PC.
Usage:
    python -m src.ingest
"""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

DATASET_HANDLE = "radheshyamkollipara/bank-customer-churn"
RAW_FILENAME = "Customer-Churn-Records.csv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def pull_dataset(destination_dir: Path = RAW_DATA_DIR) -> Path:
    """Download the Kaggle dataset and copy the raw CSV into data/raw/."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    target_path = destination_dir / RAW_FILENAME

    print(f"Downloading '{DATASET_HANDLE}' from Kaggle via kagglehub...")
    cache_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))

    source_csv = cache_dir / RAW_FILENAME
    if not source_csv.exists():
        csv_files = list(cache_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in {cache_dir}")
        source_csv = csv_files[0]

    shutil.copy2(source_csv, target_path)
    print(f"Saved raw dataset to: {target_path}")
    return target_path


def summarize_raw_csv(csv_path: Path) -> None:
    """Print a friendly, plain-English summary of the raw CSV."""
    df = pd.read_csv(csv_path)
    churn_count = int(df["Exited"].sum())
    churn_pct = df["Exited"].mean() * 100

    print("\n" + "=" * 60)
    print("RAW DATASET SUMMARY")
    print("=" * 60)
    print(f"Rows (customers): {len(df):,}")
    print(f"Columns:          {df.shape[1]}")
    print(f"Missing values:   {int(df.isna().sum().sum())}")
    print(f"Churned (Exited=1): {churn_count:,} ({churn_pct:.2f}%)")
    print(f"Stayed  (Exited=0): {len(df) - churn_count:,} ({100 - churn_pct:.2f}%)")
    print("\nAll 18 Columns:")
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx:2d}. {col:<20} (type: {df[col].dtype})")
    print("\nFirst 3 Customer Rows:")
    print(df.head(3).to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    saved_csv = pull_dataset()
    summarize_raw_csv(saved_csv)
