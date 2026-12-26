
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BASE_PATH = DATA_DIR / "final_modeling_dataset.csv"
WAITING_PATH = DATA_DIR / "waiting_time_features.csv"
PROCESS_PATH = DATA_DIR / "process_features.csv"
REMAINING_PATH = DATA_DIR / "remaining_time_dataset.csv"

OUTPUT_PATH = DATA_DIR / "experimental_modeling_dataset.csv"

KEYS = ["case_id", "prefix_length"]

TARGET = "observed_remaining_time_hours"

WAITING_FEATURES = [
    "maximum_waiting_hours",
    "average_waiting_hours",
    "waiting_periods_over_7_days",
    "waiting_periods_over_14_days",
    "waiting_after_incomplete_files_hours",
    "waiting_after_offers_hours",
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("REBUILD EXPERIMENTAL MODELING DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------------

    print("\n1. Loading datasets...")

    base_df = pd.read_csv(BASE_PATH)

    waiting_df = pd.read_csv(WAITING_PATH)

    process_df = pd.read_csv(
        PROCESS_PATH,
        usecols=KEYS
    )

    remaining_df = pd.read_csv(
        REMAINING_PATH,
        usecols=KEYS + [TARGET]
    )

    print("Base dataset:", base_df.shape)
    print("Waiting dataset:", waiting_df.shape)
    print("Process keys:", process_df.shape)
    print("Remaining dataset:", remaining_df.shape)

    # --------------------------------------------------------
    # 2. VALIDATE BASE DATASET
    # --------------------------------------------------------

    print("\n2. Validating base dataset...")

    if TARGET not in base_df.columns:
        raise ValueError(
            f"Target column not found: {TARGET}"
        )

    if base_df.isnull().any().any():
        raise ValueError(
            "Base dataset contains missing values."
        )

    print("Base dataset validation passed!")

    # --------------------------------------------------------
    # 3. RECONSTRUCT IDENTIFIERS
    # --------------------------------------------------------

    print("\n3. Reconstructing case and prefix identifiers...")

    reconstructed = process_df.merge(
        remaining_df,
        on=KEYS,
        how="inner",
        validate="one_to_one",
        sort=False
    )

    reconstructed = reconstructed[
        reconstructed[TARGET] > 0
    ].reset_index(drop=True)

    print(
        "Eligible observations:",
        len(reconstructed)
    )

    if len(reconstructed) != len(base_df):
        raise ValueError(
            "Reconstructed row count does not match base dataset. "
            f"Reconstructed: {len(reconstructed)}, "
            f"Base: {len(base_df)}"
        )

    # Confirm that reconstructed targets align with the
    # existing final modeling dataset.
    if not np.allclose(
        reconstructed[TARGET].to_numpy(),
        base_df[TARGET].to_numpy(),
        rtol=1e-9,
        atol=1e-9
    ):
        raise ValueError(
            "Reconstructed target values do not match "
            "the base dataset row order."
        )

    if reconstructed.duplicated(subset=KEYS).any():
        raise ValueError(
            "Duplicate case/prefix identifiers detected."
        )

    print("Identifiers reconstructed successfully!")
    print("Target values and row order verified!")

    # --------------------------------------------------------
    # 4. ATTACH IDENTIFIERS TO BASE DATASET
    # --------------------------------------------------------

    print("\n4. Attaching identifiers to base dataset...")

    base_df = base_df.copy()

    base_df["case_id"] = reconstructed["case_id"].values

    base_df["prefix_length"] = (
        reconstructed["prefix_length"].values
    )

    # --------------------------------------------------------
    # 5. PREPARE WAITING FEATURES
    # --------------------------------------------------------

    print("\n5. Preparing waiting-time features...")

    required_columns = KEYS + WAITING_FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in waiting_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing waiting columns: {missing_columns}"
        )

    waiting_df = waiting_df[required_columns].copy()

    if waiting_df.duplicated(subset=KEYS).any():
        raise ValueError(
            "Duplicate identifiers in waiting dataset."
        )

    print("All six waiting features verified!")

    # --------------------------------------------------------
    # 6. MERGE WAITING FEATURES
    # --------------------------------------------------------

    print("\n6. Merging datasets...")

    experimental_df = base_df.merge(
        waiting_df,
        on=KEYS,
        how="left",
        validate="one_to_one",
        sort=False
    )

    print("Merged shape:", experimental_df.shape)

    # --------------------------------------------------------
    # 7. VALIDATE MERGE
    # --------------------------------------------------------

    print("\n7. Validating merged dataset...")

    if len(experimental_df) != len(base_df):
        raise ValueError(
            "Unexpected row count after merging."
        )

    missing = experimental_df.isnull().sum()

    if missing.any():
        raise ValueError(
            "Missing values detected:\n"
            f"{missing[missing > 0]}"
        )

    if not np.allclose(
        experimental_df[TARGET].to_numpy(),
        base_df[TARGET].to_numpy(),
        rtol=1e-9,
        atol=1e-9
    ):
        raise ValueError(
            "Target values changed after merging."
        )

    print("Row count verified!")
    print("Target values preserved!")
    print("Missing values: 0")

    # --------------------------------------------------------
    # 8. REMOVE IDENTIFIERS
    # --------------------------------------------------------

    print("\n8. Removing identifiers...")

    experimental_df = experimental_df.drop(
        columns=KEYS
    )

    # --------------------------------------------------------
    # 9. FINAL VALIDATION
    # --------------------------------------------------------

    print("\n9. Final dataset validation...")

    predictor_columns = [
        col for col in experimental_df.columns
        if col != TARGET
    ]

    for feature in WAITING_FEATURES:

        if feature not in predictor_columns:
            raise ValueError(
                f"Missing predictor: {feature}"
            )

    print("Observations:", len(experimental_df))
    print("Predictors:", len(predictor_columns))
    print("Target:", TARGET)
    print("Total columns:", len(experimental_df.columns))

    print("\nWaiting features:")

    for feature in WAITING_FEATURES:
        print(" -", feature)

    # --------------------------------------------------------
    # 10. SAVE DATASET
    # --------------------------------------------------------

    print("\n10. Saving dataset...")

    experimental_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== FINAL DATASET ==========")

    print("Shape:", experimental_df.shape)
    print("Predictors:", len(predictor_columns))
    print("Missing values:", experimental_df.isnull().sum().sum())
    print("Saved:", OUTPUT_PATH)

    print(
        "\nExperimental modeling dataset rebuilt successfully!"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
