import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)
from sklearn.model_selection import train_test_split

# Load models
models = joblib.load("models.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.set_page_config(page_title="Breast Cancer AI Dashboard", layout="wide")

# Sidebar
st.sidebar.title("🧬 Dashboard Menu")
page = st.sidebar.radio("Navigate", ["Overview", "Prediction", "Analysis", "Advanced"])

# Upload dataset
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data.csv")

# ================= OVERVIEW =================
if page == "Overview":
    st.title("🧬 Breast Cancer ML Dashboard")

    st.subheader("📌 What is Breast Cancer?")
    st.write("""
    Breast cancer is a disease where abnormal cells grow uncontrollably in breast tissue.
    It can be benign (non-cancerous) or malignant (cancerous).
    """)

    # Centered Image
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.image("breast.jpg", caption="Breast Cancer Cells", use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.success("🟢 Benign Tumor")
        st.write("Non-cancerous and does not spread.")

    with col2:
        st.error("🔴 Malignant Tumor")
        st.write("Cancerous and can spread.")

    st.subheader("⚠️ Symptoms")
    st.write("""
    - Lump in breast  
    - Change in shape  
    - Nipple discharge  
    - Pain  
    """)

    st.subheader("📉 Risk Factors")
    st.write("""
    - Age  
    - Family history  
    - Lifestyle  
    """)

    st.subheader("📂 Dataset")
    st.write("Shape:", df.shape)
    st.dataframe(df, height=400)

# ================= PREDICTION =================
elif page == "Prediction":
    st.title("🔍 Tumor Prediction")

    input_data = []

    for feature in features[:5]:
        val = st.slider(feature, float(df[feature].min()), float(df[feature].max()))
        input_data.append(val)

    for feature in features[5:]:
        input_data.append(df[feature].mean())

    input_array = np.array([input_data])

    algo = st.selectbox("Algorithm", list(models.keys()))

    if st.button("Predict"):
        scaled = scaler.transform(input_array)
        model = models[algo]

        pred = model.predict(scaled)[0]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(scaled)[0]
            st.info(f"Confidence → Benign: {prob[1]*100:.2f}% | Malignant: {prob[0]*100:.2f}%")

        if pred == 1:
            st.success("✅ Benign Tumor")
        else:
            st.error("⚠️ Malignant Tumor")

# ================= ANALYSIS =================
elif page == "Analysis":
    st.title("📊 Model Performance Analysis")

    df_clean = df.copy()
    df_clean["diagnosis"] = df_clean["diagnosis"].map({"M": 0, "B": 1})

    X = df_clean.drop("diagnosis", axis=1)
    y = df_clean["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    results = []

    for name, model in models.items():
        preds = model.predict(scaler.transform(X_test))

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1 Score": f1_score(y_test, preds)
        })

    result_df = pd.DataFrame(results)
    st.dataframe(result_df)

    # Ranking
    st.subheader("🏆 Model Ranking")
    ranking_df = result_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    ranking_df.index += 1
    st.table(ranking_df[["Model", "Accuracy"]])

    best = ranking_df.iloc[0]["Model"]
    st.success(f"🥇 Best Model: {best}")

    # Graphs
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#A29BFE']
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6,5))
        ax.bar(result_df["Model"], result_df["Accuracy"], color=colors)

        for i, v in enumerate(result_df["Accuracy"]):
            ax.text(i, v+0.002, f"{v:.2f}", ha='center')

        ax.set_ylim(0.9,1.0)
        plt.xticks(rotation=30)
        st.pyplot(fig)

    with col2:
        metric = st.selectbox("Metric", ["Precision","Recall","F1 Score"])
        fig2, ax2 = plt.subplots(figsize=(6,5))
        ax2.bar(result_df["Model"], result_df[metric], color=colors)

        for i, v in enumerate(result_df[metric]):
            ax2.text(i, v+0.002, f"{v:.2f}", ha='center')

        ax2.set_ylim(0.9,1.0)
        plt.xticks(rotation=30)
        st.pyplot(fig2)

# ================= ADVANCED =================
elif page == "Advanced":
    st.title("🚀 Advanced Analysis")

    df_clean = df.copy()
    df_clean["diagnosis"] = df_clean["diagnosis"].map({"M": 0, "B": 1})

    X = df_clean.drop("diagnosis", axis=1)
    y = df_clean["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model_name = st.selectbox("Model", list(models.keys()))
    model = models[model_name]

    y_pred = model.predict(scaler.transform(X_test))

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    st.pyplot(fig)

    # ROC Curve (All Models)
    st.subheader("📈 ROC Curve (All Models)")
    fig2, ax2 = plt.subplots()

    for name, m in models.items():
        if hasattr(m, "predict_proba"):
            y_prob = m.predict_proba(scaler.transform(X_test))[:,1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            ax2.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

    ax2.plot([0,1],[0,1],'--')
    ax2.legend()
    st.pyplot(fig2)

    # Feature Importance
    if model_name == "Random Forest":
        st.subheader("Feature Importance")

        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]

        fig3, ax3 = plt.subplots()
        ax3.barh(range(len(indices)), importances[indices])
        ax3.set_yticks(range(len(indices)))
        ax3.set_yticklabels(np.array(features)[indices])
        st.pyplot(fig3)

    # Heatmap (Moved here)
    st.subheader("🔥 Feature Correlation Heatmap")
    fig4, ax4 = plt.subplots(figsize=(10,6))
    sns.heatmap(df_clean.corr(), cmap="coolwarm")
    st.pyplot(fig4)