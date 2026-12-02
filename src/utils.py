# ============================================================
# AI-Powered Financial Risk & Fraud Intelligence Platform
# Utility Functions
# ============================================================

import os
import numpy as np
import pandas as pd


# ============================================================
# 1. Get Project Root
# ============================================================

def get_project_root():
    """
    Return the root directory of the project.
    """

    return os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )


# ============================================================
# 2. Load Processed Dataset
# ============================================================

def load_processed_data(filename):
    """
    Load a processed CSV file from data/processed.
    """

    project_root = get_project_root()

    file_path = os.path.join(
        project_root,
        "data",
        "processed",
        filename
    )

    return pd.read_csv(file_path)


# ============================================================
# 3. Split Features and Target
# ============================================================

def split_features_target(
    df,
    target_column="label"
):
    """
    Separate features and target variable.
    """

    X = df.drop(
        columns=[target_column]
    )

    y = df[target_column]

    return X, y


# ============================================================
# 4. Get Class Distribution
# ============================================================

def get_class_distribution(y):
    """
    Calculate legitimate and fraud transaction counts
    and percentages.
    """

    legitimate = int(
        (y == 0).sum()
    )

    fraud = int(
        (y == 1).sum()
    )

    total = len(y)

    legitimate_percentage = (
        legitimate / total * 100
        if total > 0
        else 0
    )

    fraud_percentage = (
        fraud / total * 100
        if total > 0
        else 0
    )

    return {
        "legitimate": legitimate,
        "fraud": fraud,
        "legitimate_percentage": legitimate_percentage,
        "fraud_percentage": fraud_percentage
    }


# ============================================================
# 5. Calculate Scale Positive Weight
# ============================================================

def calculate_scale_pos_weight(y):
    """
    Calculate class imbalance weight for XGBoost.

    Formula:
        legitimate transactions / fraud transactions
    """

    negative_count = (
        y == 0
    ).sum()

    positive_count = (
        y == 1
    ).sum()

    if positive_count == 0:
        return 1.0

    return (
        negative_count /
        positive_count
    )


# ============================================================
# 6. Check Missing Values
# ============================================================

def check_missing_values(df):
    """
    Return columns containing missing values.
    """

    missing = (
        df.isnull()
        .sum()
    )

    return missing[
        missing > 0
    ]


# ============================================================
# 7. Check Infinite Values
# ============================================================

def check_infinite_values(df):
    """
    Count infinite values in numeric columns.
    """

    numeric_df = df.select_dtypes(
        include=np.number
    )

    return int(
        np.isinf(numeric_df)
        .sum()
        .sum()
    )


# ============================================================
# 8. Calculate Classification Metrics
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_probability
):
    """
    Calculate fraud classification metrics.
    """

    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        y_probability
    )

    pr_auc = average_precision_score(
        y_true,
        y_probability
    )

    return {
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }


# ============================================================
# 9. Save DataFrame
# ============================================================

def save_dataframe(
    df,
    filename,
    directory="reports"
):
    """
    Save a DataFrame to a project directory.
    """

    project_root = get_project_root()

    output_directory = os.path.join(
        project_root,
        directory
    )

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    output_path = os.path.join(
        output_directory,
        filename
    )

    df.to_csv(
        output_path,
        index=False
    )

    return output_path


# ============================================================
# 10. Print Dataset Summary
# ============================================================

def print_dataset_summary(
    df,
    name="Dataset"
):
    """
    Print a basic summary of the dataset.
    """

    print("\n" + "=" * 60)
    print(f"{name} SUMMARY")
    print("=" * 60)

    print(
        "Rows:",
        len(df)
    )

    print(
        "Columns:",
        len(df.columns)
    )

    print(
        "Missing Values:",
        df.isnull().sum().sum()
    )

    print(
        "Infinite Values:",
        check_infinite_values(df)
    )

    if "label" in df.columns:

        distribution = (
            get_class_distribution(
                df["label"]
            )
        )

        print(
            "Legitimate:",
            distribution["legitimate"]
        )

        print(
            "Fraud:",
            distribution["fraud"]
        )

        print(
            "Fraud Percentage:",
            round(
                distribution[
                    "fraud_percentage"
                ],
                4
            ),
            "%"
        )