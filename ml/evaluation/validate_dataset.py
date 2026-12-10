import pandas as pd
import numpy as np

from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "datasets" /
    "stage1_static" /
    "real_hand_landmarks.csv"
)

# Check whether dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== SIGNBRIDGE AI ==========")
print("       DATASET VALIDATION")
print("==================================")

# 1. Dataset information
print("\n1. Dataset Information")

print("Total samples:", len(df))
print("Total columns:", len(df.columns))

# 2. Expected features
features = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

missing_columns = [
    col for col in features
    if col not in df.columns
]

if missing_columns:
    print("\nMissing feature columns:", missing_columns)
else:
    print("\nAll 63 landmark features exist.")

# 3. Missing values
print("\n2. Missing Values")

print(df.isnull().sum().sum())

# 4. Class distribution
print("\n3. Class Distribution")

if "label" in df.columns:
    print(df["label"].value_counts())
else:
    raise ValueError("Label column is missing.")

# 5. Invalid numerical values
print("\n4. Numerical Validation")

if not missing_columns:
    X = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    print("Non-numeric or missing values:", X.isna().sum().sum())

    print("Infinite values:", np.isinf(X.to_numpy()).sum())

    print("\nFeature statistics:")
    print(X.describe())

    outside_range = (
        (X < 0) | (X > 1)
    ).sum().sum()

    print(
        "\nCoordinates outside [0, 1]:",
        outside_range
    )

    if outside_range:
        print(
            "Warning: Inspect these coordinates. "
            "Some landmarks can legitimately fall outside "
            "the normalized image boundaries."
        )

# 6. Duplicate records
print("\n5. Duplicate Samples")

print("Exact duplicate rows:", df.duplicated().sum())

# 7. Final status
print("\n========== VALIDATION SUMMARY ==========")

if (
    not missing_columns
    and df["label"].notna().all()
    and not df[features].isna().any().any()
    and np.isfinite(
        df[features].to_numpy(dtype=float)
    ).all()
):
    print("Basic dataset checks PASSED.")
else:
    print("Dataset has problems. Fix them before training.")

print("========================================")