# ==================================================
# AI-Powered Financial Risk & Fraud Intelligence Platform
# Model Training + MLflow Experiment Tracking
# ==================================================

import os
import sys
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_PATH = os.path.join(
    PROJECT_ROOT,
    "reports",
    "model_comparison.csv"
)

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "train_processed.csv"
)

VAL_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "val_processed.csv"
)


# ==================================================
# 2. CREATE REPORT DIRECTORY
# ==================================================

os.makedirs(
    os.path.dirname(RESULTS_PATH),
    exist_ok=True
)


# ==================================================
# 3. MLFLOW CONFIGURATION
# ==================================================

DATABASE_PATH = os.path.join(
    PROJECT_ROOT,
    "mlflow.db"
).replace("\\", "/")

mlflow.set_tracking_uri(
    f"sqlite:///{DATABASE_PATH}"
)

mlflow.set_experiment(
    "AI-Powered Financial Risk & Fraud Intelligence"
)

print(
    "\nMLflow Tracking URI:",
    mlflow.get_tracking_uri()
)


# ==================================================
# 4. IMPORT PROJECT MODULES
# ==================================================

sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from utils import (
    calculate_scale_pos_weight
)


# ==================================================
# 5. LOAD DATASETS
# ==================================================

train = pd.read_csv(
    TRAIN_PATH
)

val = pd.read_csv(
    VAL_PATH
)


print("\nDataset Loaded Successfully")

print(
    "Training Dataset:",
    train.shape
)

print(
    "Validation Dataset:",
    val.shape
)


# ==================================================
# 6. SEPARATE FEATURES AND TARGET
# ==================================================

X_train = train.drop(
    columns=["label"]
)

y_train = train["label"]


X_val = val.drop(
    columns=["label"]
)

y_val = val["label"]


print("\nFeatures Shape:", X_train.shape)

print(
    "Training Target Shape:",
    y_train.shape
)

print(
    "Validation Target Shape:",
    y_val.shape
)


# ==================================================
# 7. REMOVE HIGH-CARDINALITY IDENTIFIERS
# ==================================================

identifier_columns = [
    "AccountId",
    "SubscriptionId",
    "user_id"
]

X_train = X_train.drop(
    columns=identifier_columns,
    errors="ignore"
)

X_val = X_val.drop(
    columns=identifier_columns,
    errors="ignore"
)


print(
    "\nHigh-cardinality identifiers removed:"
)

print(
    identifier_columns
)


# ==================================================
# 8. IDENTIFY FEATURE TYPES
# ==================================================

categorical_features = (
    X_train
    .select_dtypes(
        include=["object"]
    )
    .columns
    .tolist()
)

numerical_features = (
    X_train
    .select_dtypes(
        exclude=["object"]
    )
    .columns
    .tolist()
)


print(
    "\nCategorical Features:",
    categorical_features
)

print(
    "\nNumerical Features:",
    numerical_features
)


# ==================================================
# 9. PREPROCESSOR
# ==================================================

def get_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ],
        remainder="passthrough"
    )


# ==================================================
# 10. CLASS IMBALANCE
# ==================================================

scale_pos_weight = (
    calculate_scale_pos_weight(
        y_train
    )
)

print(
    "\nScale Pos Weight:",
    round(
        scale_pos_weight,
        4
    )
)


# ==================================================
# 11. DEFINE CLASSIFICATION MODELS
# ==================================================

models = {

    "Logistic Regression":

        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ),

    "Random Forest":

        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":

        GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

    "XGBoost":

        XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
}


# ==================================================
# 12. MODEL TRAINING + MLFLOW TRACKING
# ==================================================

results = []


for name, model in models.items():

    print(
        "\n" + "=" * 60
    )

    print(
        f"Training {name}"
    )

    print(
        "=" * 60
    )


    # ----------------------------------------------
    # Create preprocessing + model pipeline
    # ----------------------------------------------

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                get_preprocessor()
            ),

            (
                "model",
                model
            )
        ]
    )


    # ----------------------------------------------
    # Start MLflow experiment run
    # ----------------------------------------------

    with mlflow.start_run(
        run_name=name
    ):


        # ------------------------------------------
        # Log Dataset Information
        # ------------------------------------------

        mlflow.log_param(
            "model_name",
            name
        )

        mlflow.log_param(
            "dataset",
            "Xente Fraud Dataset"
        )

        mlflow.log_param(
            "training_samples",
            len(X_train)
        )

        mlflow.log_param(
            "validation_samples",
            len(X_val)
        )

        mlflow.log_param(
            "legitimate_samples",
            int(
                (y_train == 0).sum()
            )
        )

        mlflow.log_param(
            "fraud_samples",
            int(
                (y_train == 1).sum()
            )
        )

        mlflow.log_param(
            "scale_pos_weight",
            scale_pos_weight
        )


        # ------------------------------------------
        # Log Hyperparameters
        # ------------------------------------------

        model_params = (
            model.get_params()
        )

        for (
            param_name,
            param_value
        ) in model_params.items():

            if isinstance(
                param_value,
                (
                    str,
                    int,
                    float,
                    bool
                )
            ) or param_value is None:

                mlflow.log_param(
                    param_name,
                    (
                        str(param_value)
                        if param_value is None
                        else param_value
                    )
                )


        # ------------------------------------------
        # Train Model
        # ------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )

        print(
            f"{name} Training Completed!"
        )


        # ------------------------------------------
        # Validation Predictions
        # ------------------------------------------

        y_val_pred = (
            pipeline.predict(
                X_val
            )
        )

        y_val_probability = (
            pipeline.predict_proba(
                X_val
            )[:, 1]
        )


        # ------------------------------------------
        # Validation Metrics
        # ------------------------------------------

        precision = precision_score(
            y_val,
            y_val_pred,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            y_val_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            y_val_pred,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_val,
            y_val_probability
        )

        pr_auc = average_precision_score(
            y_val,
            y_val_probability
        )


        # ------------------------------------------
        # Store Metrics
        # ------------------------------------------

        metrics = {

            "Precision": precision,

            "Recall": recall,

            "F1 Score": f1,

            "ROC-AUC": roc_auc,

            "PR-AUC": pr_auc

        }


        # ------------------------------------------
        # Print Metrics
        # ------------------------------------------

        print(
            "\nValidation Metrics"
        )

        print(
            "Precision:",
            round(
                metrics["Precision"],
                4
            )
        )

        print(
            "Recall:",
            round(
                metrics["Recall"],
                4
            )
        )

        print(
            "F1 Score:",
            round(
                metrics["F1 Score"],
                4
            )
        )

        print(
            "ROC-AUC:",
            round(
                metrics["ROC-AUC"],
                4
            )
        )

        print(
            "PR-AUC:",
            round(
                metrics["PR-AUC"],
                4
            )
        )


        # ------------------------------------------
        # Log Metrics to MLflow
        # ------------------------------------------

        mlflow.log_metric(
            "Precision",
            precision
        )

        mlflow.log_metric(
            "Recall",
            recall
        )

        mlflow.log_metric(
            "F1_Score",
            f1
        )

        mlflow.log_metric(
            "ROC_AUC",
            roc_auc
        )

        mlflow.log_metric(
            "PR_AUC",
            pr_auc
        )


        # ------------------------------------------
        # Log Model to MLflow
        # ------------------------------------------

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format="cloudpickle"
        )

        print(
            f"{name} Logged Successfully in MLflow!"
        )


        # ------------------------------------------
        # Store Results
        # ------------------------------------------

        results.append({

            "Model": name,

            "Precision":
                metrics["Precision"],

            "Recall":
                metrics["Recall"],

            "F1 Score":
                metrics["F1 Score"],

            "ROC-AUC":
                metrics["ROC-AUC"],

            "PR-AUC":
                metrics["PR-AUC"]

        })


# ==================================================
# 13. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(
    results
)


results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)


print("\n")

print(
    "=" * 60
)

print(
    "MODEL COMPARISON"
)

print(
    "=" * 60
)

print(
    results_df.to_string(
        index=False
    )
)


# ==================================================
# 14. SAVE MODEL COMPARISON RESULTS
# ==================================================

results_df.to_csv(
    RESULTS_PATH,
    index=False
)


# ==================================================
# 15. FINAL OUTPUT
# ==================================================

print("\n")

print(
    "=" * 60
)

print(
    "TRAINING COMPLETED SUCCESSFULLY!"
)

print(
    "=" * 60
)

print(
    "Total Models Trained:",
    len(models)
)

print(
    "Model Selection:",
    "Manual selection using MLflow"
)

print(
    "Saved Results:",
    RESULTS_PATH
)

print(
    "MLflow Experiment:",
    "AI-Powered Financial Risk & Fraud Intelligence"
)

print(
    "\nAll Models Successfully Logged in MLflow!"
)

print(
    "\nUse MLflow to manually compare the models "
    "and select the best model."
)