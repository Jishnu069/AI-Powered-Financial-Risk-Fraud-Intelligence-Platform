# ============================================================
# AI-Powered Financial Risk & Fraud Intelligence Platform
# Streamlit Frontend
# ============================================================

import os
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# Configuration
# ============================================================

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Financial Fraud Intelligence",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# Styling
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #666;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    .risk-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #ddd;
        text-align: center;
        margin-bottom: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Header
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ Financial Risk & Fraud Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered transaction risk assessment using your trained ML model.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# Backend Health Check
# ============================================================

def check_backend():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if response.status_code == 200:

            return response.json()

        return None

    except requests.RequestException:

        return None


health = check_backend()


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header("System Status")

    if health is None:

        st.error("Backend Offline")

        st.caption(
            f"Unable to connect to:\n{API_URL}"
        )

        backend_available = False
        model_available = False

    else:

        st.success("Backend Online")

        backend_available = True

        model_available = health.get(
            "model_loaded",
            False
        )

        if model_available:

            st.success("ML Model Loaded")

        else:

            st.warning("ML Model Unavailable")

            if health.get("error"):

                st.caption(
                    str(health["error"])
                )

    st.divider()

    st.subheader("Model")

    if health:

        st.write(
            f"**Name:** {health.get('model_name', 'N/A')}"
        )

        st.write(
            f"**Version:** {health.get('model_version', 'N/A')}"
        )

    st.divider()

    st.caption(
        "AI-Powered Financial Risk & Fraud Intelligence Platform"
    )


# ============================================================
# Main Tabs
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Risk Analyzer",
        "📊 Intelligence",
        "ℹ️ About"
    ]
)


# ============================================================
# TAB 1 - Risk Analyzer
# ============================================================

with tab1:

    st.header("Transaction Risk Analyzer")

    if not backend_available:

        st.error(
            "The backend API is not available. "
            "Start the FastAPI backend before making predictions."
        )

    elif not model_available:

        st.warning(
            "The backend is online, but the ML model is not loaded. "
            "Prediction is temporarily unavailable."
        )

    # --------------------------------------------------------
    # Transaction Form
    # --------------------------------------------------------

    with st.form("fraud_prediction_form"):

        st.subheader("Transaction Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            amount = st.number_input(
                "Transaction Amount",
                value=1000.0,
                step=100.0
            )

            value = st.number_input(
                "Transaction Value",
                value=1000.0,
                step=100.0
            )

            provider_id = st.selectbox(
                "Provider",
                [
                    "ProviderId_1",
                    "ProviderId_2",
                    "ProviderId_3",
                    "ProviderId_4",
                    "ProviderId_5",
                    "ProviderId_6"
                ]
            )

            product_id = st.selectbox(
                "Product",
                [f"ProductId_{i}" for i in range(1, 24)]
            )

        with col2:

            product_category = st.selectbox(
                "Product Category",
                [
                    "airtime",
                    "financial_services",
                    "utility_bill",
                    "data_bundles",
                    "tv",
                    "ticket",
                    "movies",
                    "transport",
                    "other"
                ]
            )

            channel_id = st.selectbox(
                "Channel",
                [
                    "ChannelId_1",
                    "ChannelId_2",
                    "ChannelId_3",
                    "ChannelId_5"
                ]
            )

            pricing_strategy = st.selectbox(
                "Pricing Strategy",
                [0, 1, 2, 4]
            )

            hour = st.slider(
                "Transaction Hour",
                min_value=0,
                max_value=23,
                value=12
            )

        with col3:

            day_of_week = st.slider(
                "Day of Week",
                min_value=0,
                max_value=6,
                value=2,
                help="0 = Monday, 6 = Sunday"
            )

            month = st.slider(
                "Month",
                min_value=1,
                max_value=12,
                value=1
            )

            is_weekend = st.selectbox(
                "Weekend?",
                [0, 1]
            )

        st.divider()

        st.subheader("Behavioral Information")

        col4, col5, col6 = st.columns(3)

        with col4:

            time_since_previous_transaction = st.number_input(
                "Time Since Previous Transaction",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

            previous_amount = st.number_input(
                "Previous Transaction Amount",
                value=0.0,
                step=100.0
            )

        with col5:

            previous_transaction_count = st.number_input(
                "Previous Transaction Count",
                min_value=0,
                value=0,
                step=1
            )

            previous_amount_average = st.number_input(
                "Previous Amount Average",
                min_value=0.0,
                value=0.0,
                step=100.0
            )

        with col6:

            user_previous_transaction_count = st.number_input(
                "User Previous Transaction Count",
                min_value=0,
                value=0,
                step=1
            )

            amount_change_from_previous = (
                amount - previous_amount
            )

            if previous_amount != 0:

                amount_change_ratio = (
                    amount / previous_amount
                )

            else:

                amount_change_ratio = 0.0

            st.metric(
                "Amount Change",
                f"{amount_change_from_previous:,.2f}"
            )

            st.metric(
                "Amount Change Ratio",
                f"{amount_change_ratio:.2f}"
            )

        st.divider()

        analyze = st.form_submit_button(
            "🔎 Analyze Transaction",
            use_container_width=True,
            disabled=(
                not backend_available
                or not model_available
            )
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    if analyze:

        payload = {

            "Amount": amount,

            "Value": value,

            "ProviderId": provider_id,

            "ProductId": product_id,

            "ProductCategory": product_category,

            "ChannelId": channel_id,

            "PricingStrategy": pricing_strategy,

            "hour": hour,

            "day_of_week": day_of_week,

            "month": month,

            "is_weekend": is_weekend,

            "time_since_previous_transaction":
                time_since_previous_transaction,

            "previous_amount":
                previous_amount,

            "previous_transaction_count":
                int(previous_transaction_count),

            "previous_amount_average":
                previous_amount_average,

            "user_previous_transaction_count":
                int(user_previous_transaction_count),

            "amount_change_from_previous":
                amount_change_from_previous,

            "amount_change_ratio":
                amount_change_ratio
        }

        with st.spinner("Analyzing transaction..."):

            try:

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30
                )

                if response.status_code == 200:

                    result = response.json()

                    st.success(
                        "Transaction analysis completed."
                    )

                    st.divider()

                    # ------------------------------------------------
                    # Result metrics
                    # ------------------------------------------------

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Prediction",
                            result.get(
                                "prediction_label",
                                "Unknown"
                            )
                        )

                    with col2:

                        probability = result.get(
                            "fraud_probability_percentage",
                            0
                        )

                        st.metric(
                            "Fraud Probability",
                            f"{probability:.2f}%"
                        )

                    with col3:

                        risk = result.get(
                            "risk_level",
                            "UNKNOWN"
                        )

                        st.metric(
                            "Risk Level",
                            risk
                        )

                    # ------------------------------------------------
                    # Risk chart
                    # ------------------------------------------------

                    probability_decimal = result.get(
                        "fraud_probability",
                        0
                    )

                    fig = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=probability_decimal * 100,
                            number={
                                "suffix": "%"
                            },
                            title={
                                "text":
                                    "Fraud Probability"
                            },
                            gauge={
                                "axis": {
                                    "range": [0, 100]
                                },
                                "threshold": {
                                    "line": {
                                        "width": 4
                                    },
                                    "value":
                                        probability_decimal * 100
                                }
                            }
                        )
                    )

                    fig.update_layout(
                        height=350
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    # ------------------------------------------------
                    # Interpretation
                    # ------------------------------------------------

                    st.subheader(
                        "Risk Interpretation"
                    )

                    if risk == "HIGH":

                        st.error(
                            "⚠️ High-risk transaction. "
                            "The model identifies a strong "
                            "possibility of fraudulent activity."
                        )

                    elif risk == "MEDIUM":

                        st.warning(
                            "⚠️ Medium-risk transaction. "
                            "Additional verification is recommended."
                        )

                    else:

                        st.success(
                            "✅ Low-risk transaction. "
                            "The model currently considers "
                            "this transaction likely legitimate."
                        )

                else:

                    try:

                        error_data = response.json()

                    except Exception:

                        error_data = response.text

                    st.error(
                        f"Prediction failed "
                        f"(HTTP {response.status_code})"
                    )

                    st.code(
                        str(error_data)
                    )

            except requests.RequestException as e:

                st.error(
                    "Could not connect to the backend."
                )

                st.code(
                    str(e)
                )


# ============================================================
# TAB 2 - Intelligence
# ============================================================

with tab2:

    st.header("Transaction Intelligence")

    st.write(
        "The platform combines transaction information, "
        "time-based features and historical behavioral "
        "features to estimate fraud risk."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Risk Levels")

        risk_data = pd.DataFrame(
            {
                "Risk Level": [
                    "LOW",
                    "MEDIUM",
                    "HIGH"
                ],

                "Fraud Probability": [
                    "< 30%",
                    "30% – 74.99%",
                    "≥ 75%"
                ]
            }
        )

        st.dataframe(
            risk_data,
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.subheader("Prediction Classes")

        prediction_data = pd.DataFrame(
            {
                "Prediction": [
                    "0",
                    "1"
                ],

                "Meaning": [
                    "Legitimate",
                    "Fraudulent"
                ]
            }
        )

        st.dataframe(
            prediction_data,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Features Used")

    features = [
        "Transaction Amount",
        "Transaction Value",
        "Provider",
        "Product",
        "Product Category",
        "Channel",
        "Pricing Strategy",
        "Transaction Hour",
        "Day of Week",
        "Month",
        "Weekend Indicator",
        "Time Since Previous Transaction",
        "Previous Transaction Amount",
        "Previous Transaction Count",
        "Previous Amount Average",
        "User Transaction History",
        "Amount Change",
        "Amount Change Ratio"
    ]

    feature_df = pd.DataFrame(
        {
            "Feature": features
        }
    )

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3 - About
# ============================================================

with tab3:

    st.header("About the Project")

    st.write(
        """
        **AI-Powered Financial Risk & Fraud Intelligence Platform**
        
        This project uses machine learning to identify potentially
        fraudulent financial transactions.
        
        The system consists of:
        
        - Xente financial transaction dataset
        - Data preprocessing and feature engineering
        - Machine learning classification
        - MLflow experiment tracking
        - FastAPI prediction backend
        - Streamlit interactive dashboard
        - Docker deployment
        """
    )

    st.subheader("Model Architecture")

    st.write(
        """
        The trained ML pipeline handles categorical and numerical
        transaction features and produces a fraud prediction and
        fraud probability.
        """
    )

    st.subheader("Technology Stack")

    tech = pd.DataFrame(
        {
            "Technology": [
                "Python",
                "Pandas",
                "NumPy",
                "Scikit-learn",
                "XGBoost",
                "MLflow",
                "FastAPI",
                "Streamlit",
                "Plotly",
                "Docker"
            ]
        }
    )

    st.dataframe(
        tech,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# Footer
# ============================================================

st.divider()

st.caption(
    "AI-Powered Financial Risk & Fraud Intelligence Platform | "
    "Machine Learning Fraud Detection"
)