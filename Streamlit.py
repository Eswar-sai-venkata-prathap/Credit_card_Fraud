"""
Credit Card Fraud Detection — Streamlit Web UI

Connects to the FastAPI backend (app.py) for predictions.

Run API first:   uvicorn app:app --reload
Run UI:          streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import json

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🔍",
    layout="wide"
)

API_URL = "http://localhost:8000"

# ── Header ────────────────────────────────────────────────────────
st.title("🔍 Credit Card Fraud Detection")
st.markdown("**ML-powered fraud detection using XGBoost · FastAPI + Streamlit**")
st.divider()

# ── Sidebar — API status ──────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Status")
    try:
        res = requests.get(f"{API_URL}/health", timeout=3)
        if res.status_code == 200:
            data = res.json()
            if data["model_loaded"]:
                st.success("✅ API Online")
                st.success("✅ Model Loaded")
            else:
                st.warning("⚠️ API Online but model not loaded")
        else:
            st.error("❌ API Error")
    except Exception:
        st.error("❌ API Offline — Run: uvicorn app:app --reload")

    st.divider()
    st.markdown("**Tech Stack**")
    st.markdown("- 🐍 Python")
    st.markdown("- ⚡ XGBoost")
    st.markdown("- 🚀 FastAPI")
    st.markdown("- 📊 Streamlit")
    st.markdown("- 🧪 SMOTE (imbalance)")
    st.divider()
    st.markdown("**Dataset**")
    st.markdown("- 284,807 transactions")
    st.markdown("- 492 fraud cases (0.17%)")
    st.markdown("- 28 PCA features + Amount")

# ── Tabs ──────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔎 Single Transaction", "📂 Batch Upload (CSV)", "📊 Model Info"])

# ── TAB 1: Single prediction ──────────────────────────────────────
with tab1:
    st.subheader("Check a Single Transaction")
    st.caption("Enter transaction details below to check if it is fraudulent.")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=149.62, step=0.01)
        st.markdown("**Key PCA Features (V1–V14)**")
        v1  = st.slider("V1",  -5.0, 5.0, -1.36, 0.01)
        v2  = st.slider("V2",  -5.0, 5.0, -0.07, 0.01)
        v3  = st.slider("V3",  -5.0, 5.0,  2.54, 0.01)
        v4  = st.slider("V4",  -5.0, 5.0,  1.38, 0.01)
        v5  = st.slider("V5",  -5.0, 5.0, -0.34, 0.01)
        v6  = st.slider("V6",  -5.0, 5.0,  0.46, 0.01)
        v7  = st.slider("V7",  -5.0, 5.0,  0.24, 0.01)
        v8  = st.slider("V8",  -5.0, 5.0,  0.10, 0.01)
        v9  = st.slider("V9",  -5.0, 5.0,  0.36, 0.01)
        v10 = st.slider("V10", -5.0, 5.0,  0.09, 0.01)
        v11 = st.slider("V11", -5.0, 5.0, -0.55, 0.01)
        v12 = st.slider("V12", -5.0, 5.0, -0.62, 0.01)
        v13 = st.slider("V13", -5.0, 5.0, -0.99, 0.01)
        v14 = st.slider("V14", -5.0, 5.0, -0.31, 0.01)

    with col2:
        st.markdown("**PCA Features (V15–V28)**")
        v15 = st.slider("V15", -5.0, 5.0,  1.47, 0.01)
        v16 = st.slider("V16", -5.0, 5.0, -0.47, 0.01)
        v17 = st.slider("V17", -5.0, 5.0,  0.21, 0.01)
        v18 = st.slider("V18", -5.0, 5.0,  0.03, 0.01)
        v19 = st.slider("V19", -5.0, 5.0,  0.40, 0.01)
        v20 = st.slider("V20", -5.0, 5.0,  0.25, 0.01)
        v21 = st.slider("V21", -5.0, 5.0, -0.02, 0.01)
        v22 = st.slider("V22", -5.0, 5.0,  0.28, 0.01)
        v23 = st.slider("V23", -5.0, 5.0, -0.11, 0.01)
        v24 = st.slider("V24", -5.0, 5.0,  0.07, 0.01)
        v25 = st.slider("V25", -5.0, 5.0,  0.13, 0.01)
        v26 = st.slider("V26", -5.0, 5.0, -0.19, 0.01)
        v27 = st.slider("V27", -5.0, 5.0,  0.13, 0.01)
        v28 = st.slider("V28", -5.0, 5.0, -0.02, 0.01)

    if st.button("🔍 Check Transaction", type="primary", use_container_width=True):
        payload = {
            "V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5,
            "V6": v6, "V7": v7, "V8": v8, "V9": v9, "V10": v10,
            "V11": v11, "V12": v12, "V13": v13, "V14": v14, "V15": v15,
            "V16": v16, "V17": v17, "V18": v18, "V19": v19, "V20": v20,
            "V21": v21, "V22": v22, "V23": v23, "V24": v24, "V25": v25,
            "V26": v26, "V27": v27, "V28": v28, "Amount": amount
        }
        try:
            res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if res.status_code == 200:
                result = res.json()
                st.divider()
                c1, c2, c3 = st.columns(3)

                if result["prediction"] == "FRAUD":
                    c1.error(f"🚨 {result['prediction']}")
                else:
                    c1.success(f"✅ {result['prediction']}")

                risk_color = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
                c2.metric("Confidence", f"{result['confidence']*100:.1f}%")
                c3.metric("Risk Level", f"{risk_color.get(result['risk_level'], '')} {result['risk_level']}")

                # Confidence bar
                st.progress(result["confidence"])
                st.caption(f"Fraud probability: {result['confidence']*100:.2f}%")
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Connection error: {e}. Make sure the API is running.")


# ── TAB 2: Batch upload ───────────────────────────────────────────
with tab2:
    st.subheader("Batch Transaction Check")
    st.caption("Upload a CSV file with columns V1–V28 and Amount. Time and Class columns are ignored if present.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_preview = pd.read_csv(uploaded)
        st.dataframe(df_preview.head(5), use_container_width=True)
        st.caption(f"{len(df_preview)} transactions loaded.")

        if st.button("🔍 Run Batch Fraud Check", type="primary"):
            uploaded.seek(0)
            try:
                res = requests.post(
                    f"{API_URL}/predict-batch",
                    files={"file": ("batch.csv", uploaded, "text/csv")},
                    timeout=60
                )
                if res.status_code == 200:
                    data = res.json()
                    st.divider()
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total Transactions", data["total_transactions"])
                    col2.metric("🚨 Fraud Detected", data["fraud_count"])
                    col3.metric("✅ Legitimate", data["legitimate_count"])
                    col4.metric("Fraud Rate", f"{data['fraud_rate_pct']}%")

                    results_df = pd.DataFrame(data["results"])
                    st.dataframe(results_df, use_container_width=True)

                    # Download results
                    csv_out = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button("⬇️ Download Results CSV", csv_out, "fraud_results.csv", "text/csv")
                else:
                    st.error(f"API Error: {res.text}")
            except Exception as e:
                st.error(f"Error: {e}")


# ── TAB 3: Model info ─────────────────────────────────────────────
with tab3:
    st.subheader("Model & Project Info")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🤖 Model")
        st.markdown("""
        | Property | Value |
        |---|---|
        | Algorithm | XGBoost Classifier |
        | Imbalance Handling | SMOTE oversampling |
        | Train / Test Split | 80% / 20% |
        | Estimators | 100 trees |
        | Max Depth | 6 |
        | Evaluation Metric | F1-Score, ROC-AUC |
        """)

    with col2:
        st.markdown("### 📊 Dataset")
        st.markdown("""
        | Property | Value |
        |---|---|
        | Total Transactions | 284,807 |
        | Fraud Cases | 492 (0.17%) |
        | Features | V1–V28 (PCA) + Amount |
        | Source | Kaggle / TF mirror |
        | Class Imbalance | Highly imbalanced |
        """)

    st.markdown("### 🚀 API Endpoints")
    st.code("""
GET  /         → Welcome + status
GET  /health   → Model health check
POST /predict  → Single transaction prediction
POST /predict-batch → Bulk CSV prediction
GET  /docs     → Swagger UI (auto-generated)
    """, language="text")

    st.markdown("### 💻 How to Run Locally")
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and save model
python fraud_detection.py

# 3. Start FastAPI server
uvicorn app:app --reload

# 4. Start Streamlit UI
streamlit run streamlit_app.py
    """, language="bash")