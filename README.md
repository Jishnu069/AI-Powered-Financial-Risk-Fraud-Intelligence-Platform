# AI-Powered Financial Risk & Fraud Intelligence Platform

An end-to-end machine learning platform for detecting fraudulent financial transactions and assessing transaction risk using behavioral, transactional, categorical, and time-based features.

The project combines **Machine Learning, Feature Engineering, MLflow, FastAPI, Streamlit, and Docker** into a production-style fraud detection pipeline.

---

## 🚀 Project Overview

Financial fraud is highly challenging to detect because fraudulent transactions are rare compared with legitimate transactions.

This project addresses that challenge by building a machine learning system that:

- Detects potentially fraudulent transactions
- Handles highly imbalanced transaction data
- Engineers behavioral and time-based transaction features
- Compares multiple machine learning algorithms
- Tracks experiments using MLflow
- Serves predictions through a FastAPI REST API
- Provides an interactive Streamlit dashboard
- Runs the complete application using Docker

The system is designed as an end-to-end ML application rather than a standalone model-training notebook.

---

## 🎯 Problem Statement

Financial transaction datasets typically contain a very small percentage of fraudulent transactions.

In this dataset:

| Dataset | Transactions | Fraudulent | Legitimate |
|---|---:|---:|---:|
| Training | 66,963 | 104 | 66,859 |
| Validation | 14,349 | 39 | 14,310 |
| Test | 14,350 | 50 | 14,300 |

This represents a highly imbalanced classification problem.

The objective is to identify fraudulent transactions while minimizing false alarms and maintaining useful precision and recall.

### Target Variable

```text
0 → Legitimate
1 → Fraudulent
```

---

## 📊 Dataset

The project uses the **Xente mobile-money transaction dataset**, containing transaction-level information from a mobile financial services environment.

Important transaction attributes include:

- Transaction amount
- Transaction value
- Provider
- Product
- Product category
- Channel
- Pricing strategy
- Transaction timestamp
- Customer/account identifiers
- Fraud label

The original dataset is not included in this repository because of dataset size and redistribution considerations.

---

## 🔍 Exploratory Data Analysis

The analysis identified several important characteristics of the transaction data.

### Class Imbalance

Fraudulent transactions represent only a very small portion of the dataset.

This makes accuracy a poor primary evaluation metric.

Therefore, the project focuses on:

- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC

### Transaction Amount

Fraudulent transactions showed substantially higher transaction amounts compared with legitimate transactions.

### Product Category

Different product categories showed different fraud rates, indicating that transaction type can provide useful predictive information.

### Provider

Fraud rates varied between transaction providers.

### Transaction Channel

Fraud risk also varied across transaction channels.

### Time-Based Patterns

Fraud rates varied across different transaction hours, making temporal features useful for prediction.

---

## 🧠 Feature Engineering

Several additional features were created to capture transaction behavior.

### Time Features

```text
hour
day_of_week
month
is_weekend
hour_sin
hour_cos
```

Cyclical encoding was used for the transaction hour so that the model can better represent the relationship between late-night and early-morning hours.

### Transaction Amount Features

```text
amount_abs
amount_value_diff
amount_value_ratio
```

These features capture the relationship between transaction amount and transaction value.

### Behavioral Features

Historical transaction behavior was incorporated using chronological processing.

```text
time_since_previous_transaction
previous_amount
previous_transaction_count
previous_amount_average
user_previous_transaction_count
amount_change_from_previous
amount_change_ratio
```

These features help the model identify unusual changes in transaction behavior.

Importantly, historical features were calculated using **previous transactions only**, helping prevent future information from leaking into earlier transactions.

---

## ⚙️ Data Preprocessing

The preprocessing pipeline performs:

1. Dataset loading
2. Timestamp conversion
3. Chronological ordering
4. Missing-value checking
5. Infinite-value checking
6. Time feature extraction
7. Cyclical feature generation
8. Transaction amount feature engineering
9. Historical behavioral feature engineering
10. Categorical feature preparation
11. Processed dataset generation

The chronological train, validation, and test split is preserved.

---

## 🤖 Machine Learning Models

Four machine learning algorithms were evaluated:

### 1. Logistic Regression

Used as a strong interpretable baseline for binary classification.

### 2. Random Forest

An ensemble of decision trees capable of capturing nonlinear relationships between transaction characteristics.

### 3. Gradient Boosting

A boosting-based model that builds an ensemble of weak learners sequentially.

### 4. XGBoost

A powerful gradient-boosting algorithm commonly used for structured/tabular machine learning problems.

---

## 📈 Model Comparison

Models were evaluated on the validation dataset.

| Model | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.8500** | 0.4359 | **0.5763** | 0.8189 | **0.5080** |
| Gradient Boosting | 0.8889 | 0.4103 | 0.5614 | 0.7428 | 0.4798 |
| Logistic Regression | 0.5366 | **0.5641** | 0.5500 | **0.9291** | 0.4120 |
| XGBoost | 0.4419 | 0.4872 | 0.4634 | 0.8869 | 0.3003 |

### Model Selection

Because fraud detection is highly imbalanced, **F1 Score and PR-AUC** were given strong consideration rather than relying on accuracy alone.

Random Forest achieved the strongest validation F1 Score and PR-AUC among the evaluated models.

The selected model was registered in MLflow as:

```text
Model Name: bestmodel
Version: 1
```

---

## 🧪 MLflow Experiment Tracking

MLflow is used to manage machine learning experiments.

The training pipeline records:

- Model parameters
- Validation metrics
- Model artifacts
- Experiment runs
- Trained model pipelines

The project uses the MLflow Model Registry to manage the selected model.

Example model:

```text
bestmodel
└── Version 1
```

This provides a structured way to track and manage trained models instead of manually handling model files.

---

## 🏗️ System Architecture

```text
                    ┌───────────────────────┐
                    │      User / Browser    │
                    └───────────┬───────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │  Streamlit Frontend   │
                    │       Port 8501       │
                    └───────────┬───────────┘
                                │
                         HTTP REST API
                                │
                                ▼
                    ┌───────────────────────┐
                    │    FastAPI Backend    │
                    │       Port 8000       │
                    └───────────┬───────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │  MLflow Model        │
                    │     bestmodel v1      │
                    └───────────┬───────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │ Fraud Risk Prediction │
                    │                       │
                    │ Legitimate / Fraud    │
                    │ Probability           │
                    │ Risk Level             │
                    └───────────────────────┘
```

---

## 🖥️ Application Features

### Risk Analyzer

The Streamlit dashboard allows users to enter transaction information and receive:

- Fraud prediction
- Fraud probability
- Risk classification
- Transaction risk interpretation

### Risk Levels

The application categorizes predicted fraud probability into three levels:

```text
Probability >= 0.75
        ↓
      HIGH

0.30 <= Probability < 0.75
        ↓
     MEDIUM

Probability < 0.30
        ↓
       LOW
```

These thresholds are used as application-level risk categories and can be adjusted for different business requirements.

---

## 🔌 FastAPI Backend

The backend exposes REST endpoints for model interaction.

### Available Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Backend/model health check |
| `/model-info` | GET | Model information |
| `/predict` | POST | Fraud prediction |

Interactive API documentation is available through FastAPI's Swagger interface.

```text
http://localhost:8000/docs
```

---

## 🐳 Docker Deployment

The complete application is containerized using Docker.

Two services are used:

```text
fraud_backend
fraud_frontend
```

### Backend

```text
FastAPI
+
MLflow
+
Scikit-learn
+
XGBoost
```

### Frontend

```text
Streamlit
+
Requests
+
Plotly
```

Docker Compose manages communication between the services.

---

## 📁 Project Structure

```text
AI-Powered-Financial-Risk-Fraud-Intelligence-Platform/
│
├── backend/
│   ├── Dockerfile
│   ├── main.py
│   ├── requirements.txt
│   └── schemas.py
│
├── frontend/
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
│
├── notebook/
│   └── eda.ipynb
│
├── reports/
│   └── model_comparison.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── utils.py
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used

### Programming

- Python
- SQL

### Data Processing

- Pandas
- NumPy

### Machine Learning

- Scikit-learn
- Random Forest
- Gradient Boosting
- XGBoost
- Logistic Regression

### Visualization

- Matplotlib
- Seaborn
- Plotly

### Experiment Tracking

- MLflow

### Backend

- FastAPI
- Uvicorn
- Pydantic

### Frontend

- Streamlit
- Plotly

### Deployment

- Docker
- Docker Compose

### Development

- Jupyter Notebook
- VS Code
- Git
- GitHub

---

## 🚀 How to Run the Project

### Prerequisites

Install:

- Python 3.11+
- Docker Desktop
- Git

Make sure Docker Desktop is running before starting the application.

---

### 1. Clone the Repository

```bash
git clone https://github.com/Jishnu069/AI-Powered-Financial-Risk-Fraud-Intelligence-Platform.git
```

Navigate into the project:

```bash
cd AI-Powered-Financial-Risk-Fraud-Intelligence-Platform
```

---

### 2. Start the Application with Docker

```bash
docker compose up --build -d
```

Check the containers:

```bash
docker compose ps
```

Expected services:

```text
fraud_backend
fraud_frontend
```

---

### 3. Open the Frontend

Open:

```text
http://localhost:8501
```

---

### 4. Open the API Documentation

Open:

```text
http://localhost:8000/docs
```

---

### 5. Check Backend Health

```text
http://localhost:8000/health
```

---

## 🧪 Local Model Training

If you want to reproduce the training process locally, install the required dependencies and run:

```bash
python src/preprocessing.py
```

Then train the models:

```bash
python src/train.py
```

The training pipeline evaluates the four machine learning models and records their experiments using MLflow.

---

## 📌 Important Notes

### Dataset

The original transaction datasets are not included in this repository.

Place the required datasets under:

```text
data/raw/
```

with:

```text
train.csv
val.csv
test.csv
```

### MLflow Artifacts

MLflow tracking files and generated model artifacts are excluded from GitHub using `.gitignore`.

This keeps the repository lightweight and avoids committing large generated artifacts.

### Class Imbalance

The dataset contains very few fraudulent transactions compared with legitimate transactions.

Therefore, model evaluation should focus on:

- Precision
- Recall
- F1 Score
- PR-AUC
- ROC-AUC

rather than accuracy alone.

---

## 🔮 Future Improvements

Potential improvements include:

- Real-time transaction monitoring
- Automated model retraining
- Model drift detection
- SHAP-based explainability
- Feature importance visualization
- User-level anomaly detection
- Alert management
- Transaction history visualization
- Model performance monitoring
- Cloud deployment
- Authentication and role-based access
- Production database integration
- Automated CI/CD pipeline

---

## 🎓 Key Learning Outcomes

This project demonstrates practical experience in:

- End-to-end machine learning development
- Fraud detection
- Imbalanced classification
- Feature engineering
- Behavioral analytics
- Time-based feature engineering
- Model comparison
- MLflow experiment tracking
- Model registry
- REST API development
- Streamlit application development
- Docker containerization
- Docker Compose
- Git and GitHub
- Production-oriented ML project structure

---

## 👨‍💻 Author

**Jishnu SJ**

B.Tech — Artificial Intelligence & Data Science

---

## ⭐ Project Highlights

```text
✔ Real-world financial transaction data
✔ Highly imbalanced fraud classification
✔ Behavioral feature engineering
✔ Multiple ML model comparison
✔ MLflow experiment tracking
✔ MLflow model registry
✔ FastAPI REST API
✔ Interactive Streamlit dashboard
✔ Dockerized deployment
✔ End-to-end ML pipeline
```

---

## 📄 License

This project is intended for educational, portfolio, and demonstration purposes.