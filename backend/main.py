import os
import math
import traceback

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import TransactionRequest


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MLFLOW_DB = os.path.join(
    PROJECT_ROOT,
    "mlflow.db"
)

MODEL_PATH = (
    "/app/mlruns/1/models/"
    "m-636bdae89bd54bc78066ed3d57c01dd4/"
    "artifacts"
)

LOCAL_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "mlruns",
    "1",
    "models",
    "m-636bdae89bd54bc78066ed3d57c01dd4",
    "artifacts"
)

MODEL_NAME = "bestmodel"
MODEL_VERSION = "1"


# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="Financial Risk & Fraud Intelligence API",
    description="AI-powered financial fraud detection API",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Global Model
# ============================================================

model = None
model_error = None


# ============================================================
# Load Model
# ============================================================

def load_model():

    global model
    global model_error

    try:

        print("=" * 60)
        print("Loading Financial Fraud Detection Model")
        print("=" * 60)

        print(f"Model Name: {MODEL_NAME}")
        print(f"Model Version: {MODEL_VERSION}")

        # ----------------------------------------------------
        # Docker
        # ----------------------------------------------------

        if os.path.exists(MODEL_PATH):

            print("Environment: Docker")
            print(f"Model Path: {MODEL_PATH}")

            model = mlflow.sklearn.load_model(
                MODEL_PATH
            )

        # ----------------------------------------------------
        # Local Windows
        # ----------------------------------------------------

        elif os.path.exists(LOCAL_MODEL_PATH):

            print("Environment: Local")
            print(
                f"Model Path: {LOCAL_MODEL_PATH}"
            )

            model = mlflow.sklearn.load_model(
                LOCAL_MODEL_PATH
            )

        else:

            raise FileNotFoundError(
                "MLflow model artifact was not found.\n"
                f"Docker path: {MODEL_PATH}\n"
                f"Local path: {LOCAL_MODEL_PATH}"
            )

        model_error = None

        print()
        print("Model loaded successfully.")
        print(
            f"Model Type: {type(model).__name__}"
        )
        print("=" * 60)

    except Exception as e:

        model = None
        model_error = str(e)

        print("=" * 60)
        print("MODEL LOADING FAILED")
        print("=" * 60)
        print(str(e))
        print()
        traceback.print_exc()
        print("=" * 60)


# Load model at startup
load_model()


# ============================================================
# Safe Number
# ============================================================

def safe_float(value, default=0.0):

    try:

        value = float(value)

        if not math.isfinite(value):

            return default

        return value

    except Exception:

        return default


# ============================================================
# Feature Engineering
# ============================================================

def create_features(transaction):

    amount = safe_float(
        transaction.Amount
    )

    value = safe_float(
        transaction.Value
    )

    previous_amount = safe_float(
        transaction.previous_amount
    )

    previous_amount_average = safe_float(
        transaction.previous_amount_average
    )

    # --------------------------------------------------------
    # Amount features
    # --------------------------------------------------------

    amount_abs = abs(amount)

    amount_value_diff = (
        amount - value
    )

    if value != 0:

        amount_value_ratio = (
            amount / value
        )

    else:

        amount_value_ratio = 0.0

    # --------------------------------------------------------
    # Time features
    # --------------------------------------------------------

    hour = int(
        transaction.hour
    )

    hour_sin = np.sin(
        2 * np.pi * hour / 24
    )

    hour_cos = np.cos(
        2 * np.pi * hour / 24
    )

    # --------------------------------------------------------
    # Feature dataframe
    # --------------------------------------------------------

    data = {

        "ProviderId":
            transaction.ProviderId,

        "ProductId":
            transaction.ProductId,

        "ProductCategory":
            transaction.ProductCategory,

        "ChannelId":
            transaction.ChannelId,

        "Amount":
            amount,

        "Value":
            value,

        "PricingStrategy":
            transaction.PricingStrategy,

        "hour":
            hour,

        "day_of_week":
            transaction.day_of_week,

        "month":
            transaction.month,

        "is_weekend":
            transaction.is_weekend,

        "hour_sin":
            hour_sin,

        "hour_cos":
            hour_cos,

        "amount_abs":
            amount_abs,

        "amount_value_diff":
            amount_value_diff,

        "amount_value_ratio":
            amount_value_ratio,

        "time_since_previous_transaction":
            safe_float(
                transaction.time_since_previous_transaction
            ),

        "previous_amount":
            previous_amount,

        "previous_transaction_count":
            transaction.previous_transaction_count,

        "previous_amount_average":
            previous_amount_average,

        "user_previous_transaction_count":
            transaction.user_previous_transaction_count,

        "amount_change_from_previous":
            safe_float(
                transaction.amount_change_from_previous
            ),

        "amount_change_ratio":
            safe_float(
                transaction.amount_change_ratio
            )
    }

    return pd.DataFrame([data])


# ============================================================
# Risk Level
# ============================================================

def get_risk_level(probability):

    if probability >= 0.75:

        return "HIGH"

    if probability >= 0.30:

        return "MEDIUM"

    return "LOW"


# ============================================================
# Root
# ============================================================

@app.get("/")
def root():

    return {

        "application":
            "AI-Powered Financial Risk & Fraud Intelligence Platform",

        "status":
            "running",

        "model":
            MODEL_NAME,

        "version":
            MODEL_VERSION,

        "model_loaded":
            model is not None
    }


# ============================================================
# Health
# ============================================================

@app.get("/health")
def health():

    return {

        "status":
            "healthy",

        "model_loaded":
            model is not None,

        "model_name":
            MODEL_NAME,

        "model_version":
            MODEL_VERSION,

        "error":
            model_error
    }


# ============================================================
# Model Information
# ============================================================

@app.get("/model-info")
def model_info():

    return {

        "model_loaded":
            model is not None,

        "model_name":
            MODEL_NAME,

        "model_version":
            MODEL_VERSION,

        "model_type":
            type(model).__name__
            if model is not None
            else None,

        "error":
            model_error
    }


# ============================================================
# Prediction
# ============================================================

@app.post("/predict")
def predict(transaction: TransactionRequest):

    if model is None:

        raise HTTPException(

            status_code=503,

            detail={
                "message":
                    "Fraud detection model is unavailable.",

                "model":
                    MODEL_NAME,

                "version":
                    MODEL_VERSION,

                "error":
                    model_error
            }
        )

    try:

        features = create_features(
            transaction
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        prediction = model.predict(
            features
        )

        prediction_value = int(
            prediction[0]
        )

        # ----------------------------------------------------
        # Probability
        # ----------------------------------------------------

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = (
                model.predict_proba(
                    features
                )
            )

            fraud_probability = float(
                probabilities[0][1]
            )

        else:

            fraud_probability = float(
                prediction_value
            )

        fraud_probability = max(
            0.0,
            min(
                1.0,
                fraud_probability
            )
        )

        fraud_percentage = (
            fraud_probability * 100
        )

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        if prediction_value == 1:

            prediction_label = "Fraudulent"

        else:

            prediction_label = "Legitimate"

        risk_level = get_risk_level(
            fraud_probability
        )

        # ----------------------------------------------------
        # Response
        # ----------------------------------------------------

        return {

            "success":
                True,

            "prediction":
                prediction_value,

            "prediction_label":
                prediction_label,

            "fraud_probability":
                round(
                    fraud_probability,
                    6
                ),

            "fraud_probability_percentage":
                round(
                    fraud_percentage,
                    2
                ),

            "risk_level":
                risk_level
        }

    except Exception as e:

        traceback.print_exc()

        raise HTTPException(

            status_code=500,

            detail={
                "message":
                    "Prediction failed.",

                "error":
                    str(e)
            }
        )