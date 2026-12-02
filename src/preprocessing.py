# ============================================================
# AI-Powered Financial Risk & Fraud Intelligence Platform
# Data Preprocessing + Feature Engineering
# ============================================================

import os
import numpy as np
import pandas as pd


# ============================================================
# 1. Project Paths
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "train.csv"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "val.csv"
)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "test.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed"
)


# ============================================================
# 2. Load Datasets
# ============================================================

train = pd.read_csv(TRAIN_PATH)
val = pd.read_csv(VAL_PATH)
test = pd.read_csv(TEST_PATH)

print("Datasets loaded successfully.")

print("Train shape:", train.shape)
print("Validation shape:", val.shape)
print("Test shape:", test.shape)


# ============================================================
# 3. Basic Preprocessing
# ============================================================

def basic_preprocessing(df):

    df = df.copy()

    # --------------------------------------------------------
    # Convert timestamp
    # --------------------------------------------------------

    df["ts"] = pd.to_datetime(
        df["ts"],
        utc=True
    )

    # --------------------------------------------------------
    # Time Features
    # --------------------------------------------------------

    df["hour"] = df["ts"].dt.hour

    df["day_of_week"] = (
    df["ts"].dt.day_of_week
)
    df["month"] = (
        df["ts"].dt.month
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # --------------------------------------------------------
    # Cyclic Hour Features
    # --------------------------------------------------------

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # --------------------------------------------------------
    # Amount Features
    # --------------------------------------------------------

    df["amount_abs"] = (
        df["Amount"].abs()
    )

    df["amount_value_diff"] = (
        df["Value"]
        - df["amount_abs"]
    )

    df["amount_value_ratio"] = (
        df["amount_abs"]
        /
        df["Value"]
        .abs()
        .replace(0, 1)
    )

    # --------------------------------------------------------
    # Drop Unnecessary / Constant Columns
    # --------------------------------------------------------

    columns_to_drop = [
        "TransactionId",
        "BatchId",
        "CurrencyCode",
        "CountryCode",
        "seen_user"
    ]

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    return df


# ============================================================
# 4. Apply Basic Preprocessing
# ============================================================

train_processed = basic_preprocessing(train)

val_processed = basic_preprocessing(val)

test_processed = basic_preprocessing(test)


# ============================================================
# 5. Sort Chronologically
# ============================================================

train_processed = (
    train_processed
    .sort_values("ts")
    .reset_index(drop=True)
)

val_processed = (
    val_processed
    .sort_values("ts")
    .reset_index(drop=True)
)

test_processed = (
    test_processed
    .sort_values("ts")
    .reset_index(drop=True)
)


# ============================================================
# 6. Behavioral Feature Engineering
# ============================================================

def add_behavioral_features(
    train_df,
    val_df,
    test_df
):

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    # --------------------------------------------------------
    # Mark dataset
    # --------------------------------------------------------

    train_df["_split"] = "train"
    val_df["_split"] = "val"
    test_df["_split"] = "test"

    # --------------------------------------------------------
    # Temporarily combine datasets
    #
    # This allows historical features to follow the real
    # transaction timeline.
    # --------------------------------------------------------

    combined = pd.concat(
        [
            train_df,
            val_df,
            test_df
        ],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Sort by transaction timestamp
    # --------------------------------------------------------

    combined = (
        combined
        .sort_values("ts")
        .reset_index(drop=True)
    )

    # ========================================================
    # ACCOUNT HISTORY
    # ========================================================

    # Previous transaction time
    combined["previous_transaction_time"] = (
        combined
        .groupby("AccountId")["ts"]
        .shift(1)
    )

    # Time since previous transaction
    combined["time_since_previous_transaction"] = (
        combined["ts"]
        -
        combined["previous_transaction_time"]
    ).dt.total_seconds()

    # Previous transaction amount
    combined["previous_amount"] = (
        combined
        .groupby("AccountId")["Amount"]
        .shift(1)
    )

    # Number of previous transactions
    combined["previous_transaction_count"] = (
        combined
        .groupby("AccountId")
        .cumcount()
    )

    # --------------------------------------------------------
    # Previous average transaction amount
    # --------------------------------------------------------

    combined["previous_amount_sum"] = (
        combined
        .groupby("AccountId")["amount_abs"]
        .cumsum()
        -
        combined["amount_abs"]
    )

    combined["previous_amount_average"] = np.where(
        combined["previous_transaction_count"] > 0,

        combined["previous_amount_sum"]
        /
        combined["previous_transaction_count"],

        0
    )

    # ========================================================
    # USER HISTORY
    # ========================================================

    combined["user_previous_transaction_count"] = (
        combined
        .groupby("user_id")
        .cumcount()
    )

    # ========================================================
    # AMOUNT BEHAVIOR
    # ========================================================

    # Difference from previous transaction
    combined["amount_change_from_previous"] = (
        combined["amount_abs"]
        -
        combined["previous_amount"]
        .fillna(0)
        .abs()
    )

    # Ratio compared with previous transaction
    combined["amount_change_ratio"] = (
        combined["amount_abs"]
        /
        combined["previous_amount"]
        .abs()
        .replace(0, 1)
        .fillna(1)
    )

    # ========================================================
    # Remove Temporary Columns
    # ========================================================

    combined = combined.drop(
        columns=[
            "previous_transaction_time",
            "previous_amount_sum"
        ]
    )

    # ========================================================
    # Restore Original Splits
    # ========================================================

    train_result = combined[
        combined["_split"] == "train"
    ].copy()

    val_result = combined[
        combined["_split"] == "val"
    ].copy()

    test_result = combined[
        combined["_split"] == "test"
    ].copy()

    # Remove split indicator
    train_result = train_result.drop(
        columns=["_split"]
    )

    val_result = val_result.drop(
        columns=["_split"]
    )

    test_result = test_result.drop(
        columns=["_split"]
    )

    return (
        train_result,
        val_result,
        test_result
    )


# ============================================================
# 7. Create Behavioral Features
# ============================================================

(
    train_processed,
    val_processed,
    test_processed
) = add_behavioral_features(
    train_processed,
    val_processed,
    test_processed
)


# ============================================================
# 8. Handle Missing Values
# ============================================================

history_columns = [
    "time_since_previous_transaction",
    "previous_amount"
]

for column in history_columns:

    train_processed[column] = (
        train_processed[column]
        .fillna(0)
    )

    val_processed[column] = (
        val_processed[column]
        .fillna(0)
    )

    test_processed[column] = (
        test_processed[column]
        .fillna(0)
    )


# ============================================================
# 9. Handle Infinite Values
# ============================================================

train_processed = train_processed.replace(
    [np.inf, -np.inf],
    np.nan
)

val_processed = val_processed.replace(
    [np.inf, -np.inf],
    np.nan
)

test_processed = test_processed.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 10. Fill Remaining Numeric Missing Values
# ============================================================

for df in [
    train_processed,
    val_processed,
    test_processed
]:

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    df[numeric_columns] = (
        df[numeric_columns]
        .fillna(0)
    )


# ============================================================
# 11. Remove Timestamp
# ============================================================

train_processed = train_processed.drop(
    columns=["ts"]
)

val_processed = val_processed.drop(
    columns=["ts"]
)

test_processed = test_processed.drop(
    columns=["ts"]
)


# ============================================================
# 12. Create Processed Directory
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# 13. Save Processed Datasets
# ============================================================

train_processed.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "train_processed.csv"
    ),
    index=False
)

val_processed.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "val_processed.csv"
    ),
    index=False
)

test_processed.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_processed.csv"
    ),
    index=False
)


# ============================================================
# 14. Final Validation
# ============================================================

print("\n")
print("=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print(
    "\nProcessed Train Shape:",
    train_processed.shape
)

print(
    "Processed Validation Shape:",
    val_processed.shape
)

print(
    "Processed Test Shape:",
    test_processed.shape
)

print("\nFinal Features:")

for column in train_processed.columns:
    print("-", column)

print("\nMissing Values:")

print(
    "Train:",
    train_processed.isnull().sum().sum()
)

print(
    "Validation:",
    val_processed.isnull().sum().sum()
)

print(
    "Test:",
    test_processed.isnull().sum().sum()
)

print("\nInfinite Values:")

print(
    "Train:",
    np.isinf(
        train_processed
        .select_dtypes(include=np.number)
    ).sum().sum()
)

print(
    "Validation:",
    np.isinf(
        val_processed
        .select_dtypes(include=np.number)
    ).sum().sum()
)

print(
    "Test:",
    np.isinf(
        test_processed
        .select_dtypes(include=np.number)
    ).sum().sum()
)

print("\nSaved Files:")

print(
    os.path.join(
        OUTPUT_DIR,
        "train_processed.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "val_processed.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "test_processed.csv"
    )
)

print("\n" + "=" * 65)
print("READY FOR MODEL TRAINING")
print("=" * 65)