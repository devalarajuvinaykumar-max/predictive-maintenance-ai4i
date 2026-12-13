from pathlib import Path  # Handle cross-platform file paths cleanly
import pandas as pd  # Load and inspect tabular datasets


def main() -> None:  # Entry point for the Stage 1 data audit
    project_root = Path(__file__).resolve().parent.parent  # Resolve repo root from src/audit.py
    data_path = project_root / "data" / "raw" / "ai4i2020.csv"  # Expected path to raw CSV

    if not data_path.exists():  # Fail early with a clear message if CSV is missing
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)  # Read raw dataset into memory

    print("=== DATASET SHAPE & MISSING VALUES ===")
    print(f"Rows: {len(df)}, Columns: {df.shape[1]}")  # Total rows and columns
    print(f"Total missing cells: {int(df.isna().sum().sum())}")  # Check for nulls across entire table

    print("\n=== COLUMN TYPES ===")
    print(df.dtypes.to_string())  # Show each column name and pandas dtype

    target_col = "Machine failure"  # Binary target: 1 = failure, 0 = no failure
    if target_col not in df.columns:  # Guard against unexpected column naming
        raise KeyError(f"Target column '{target_col}' not found.")

    counts = df[target_col].value_counts().sort_index()  # Count class 0 and class 1 rows
    failure_rate = df[target_col].mean() * 100.0  # Percentage of rows with failure == 1

    print("\n=== TARGET DISTRIBUTION (CLASS IMBALANCE) ===")
    print(f"No Failure (0): {int(counts.get(0, 0))}")  # Healthy machine count
    print(f"Failure    (1): {int(counts.get(1, 0))}")  # Failed machine count
    print(f"Failure Rate  : {failure_rate:.2f}%")  # ~3.39% in AI4I 2020

    leakage_cols = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]  # IDs + failure sub-flags
    present_leakage = [col for col in leakage_cols if col in df.columns]  # Columns found in raw CSV
    feature_cols = [c for c in df.columns if c not in leakage_cols + [target_col]]  # Candidate inputs

    print("\n=== LEAKAGE AUDIT ===")
    print(f"Leakage columns to drop ({len(present_leakage)}): {present_leakage}")  # Confirm leakage list
    print(f"Clean candidate features ({len(feature_cols)}): {feature_cols}")  # True sensors + Type


if __name__ == "__main__":  # Run audit only when executed directly
    main()