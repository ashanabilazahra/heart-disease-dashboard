{\rtf1\ansi\ansicpg1252\cocoartf2870
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\froman\fcharset0 Times-Roman;\f1\fnil\fcharset0 AppleColorEmoji;}
{\colortbl;\red255\green255\blue255;\red0\green0\blue0;}
{\*\expandedcolortbl;;\cssrgb\c0\c0\c0;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\deftab720
\pard\pardeftab720\partightenfactor0

\f0\fs24 \cf0 \expnd0\expndtw0\kerning0
import os\
import gdown\
import joblib\
import streamlit as st\
import pandas as pd\
import numpy as np\
import plotly.express as px\
\
st.set_page_config(\
    page_title="CardioGuard AI - Heart Disease Dashboard",\
    page_icon="
\f1 \uc0\u10084 \u65039 
\f0 ",\
    layout="wide"\
)\
\
# Load Dataset & Saved Artifacts\
@st.cache_data\
def load_data():\
    file_id = '1RBexXQos4DSrZ8xCcZ6O3xBcL4-npIxx'\
    url = f'https://drive.google.com/uc?id=\{file_id\}'\
    output = 'heart_disease.csv'\
    if not os.path.exists(output):\
        gdown.download(url, output, quiet=True)\
    return pd.read_csv(output).dropna()\
\
@st.cache_resource\
def load_artifacts():\
    scaler = joblib.load('scaler.pkl')\
    pca = joblib.load('pca.pkl')\
    model = joblib.load('best_heart_model.pkl')\
    comparison_df = pd.read_csv('model_comparison.csv')\
    return scaler, pca, model, comparison_df\
\
df = load_data()\
scaler, pca, best_model, comparison_df = load_artifacts()\
\
# Header & Top KPIs\
st.title("
\f1 \uc0\u10084 \u65039 
\f0  CardioGuard AI: Heart Disease Prediction & Analysis")\
st.markdown("Interactive clinical dashboard powered by **StandardScaler**, **PCA (9 Components)**, and **Tuned Random Forest**.")\
\
c1, c2, c3, c4 = st.columns(4)\
c1.metric("Total Patient Records", f"\{len(df)\}")\
c2.metric("Heart Disease Cases (Target 1)", f"\{int(df['target'].sum())\} (\{df['target'].mean()*100:.1f\}%)")\
c3.metric("PCA Variance Retained", f"\{np.sum(pca.explained_variance_ratio_)*100:.2f\}%")\
best_acc = comparison_df.sort_values(by='Accuracy', ascending=False).iloc[0]['Accuracy']\
c4.metric("Top Model Accuracy", f"\{best_acc*100:.2f\}%")\
\
st.divider()\
\
tab1, tab2, tab3 = st.tabs([\
    "
\f1 \uc0\u55358 \u56954 
\f0  Patient Risk Simulator",\
    "
\f1 \uc0\u55357 \u56522 
\f0  Exploratory Data Analysis (EDA)",\
    "
\f1 \uc0\u9881 \u65039 
\f0  Model Performance Comparison"\
])\
\
# TAB 1: Real-Time Prediction\
with tab1:\
    st.subheader("Enter Patient Clinical & Lab Parameters")\
    with st.form("patient_form"):\
        col1, col2, col3 = st.columns(3)\
        with col1:\
            age = st.number_input("Age (age)", 18, 100, 54)\
            sex = st.selectbox("Sex (sex)", [1, 0], format_func=lambda x: "Male (1)" if x == 1 else "Female (0)")\
            cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])\
            trestbps = st.number_input("Resting Blood Pressure (trestbps)", 80, 220, 130)\
            chol = st.number_input("Serum Cholesterol (chol)", 100, 600, 246)\
        with col2:\
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", [0, 1])\
            restecg = st.selectbox("Resting ECG Results (restecg)", [0, 1, 2])\
            thalach = st.number_input("Max Heart Rate Achieved (thalach)", 60, 220, 150)\
            exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])\
        with col3:\
            oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 7.0, 1.2, step=0.1)\
            slope = st.selectbox("Slope of Peak Exercise ST (slope)", [0, 1, 2])\
            ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", [0, 1, 2, 3, 4])\
            thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])\
\
        submitted = st.form_submit_button("
\f1 \uc0\u55357 \u56589 
\f0  Predict Heart Disease Risk", use_container_width=True)\
\
    if submitted:\
        feature_cols = df.drop('target', axis=1).columns\
        input_data = pd.DataFrame([\{\
            'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,\
            'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,\
            'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal\
        \}])[feature_cols]\
\
        scaled_data = scaler.transform(input_data)\
        pca_data = pca.transform(scaled_data)\
        pred = best_model.predict(pca_data)[0]\
        prob = best_model.predict_proba(pca_data)[0][1]\
\
        if pred == 1:\
            st.error(f"
\f1 \uc0\u9888 \u65039 
\f0  **High Risk Detected: Heart Disease (Class 1)** \'97 Risk Probability: **\{prob*100:.2f\}%**")\
        else:\
            st.success(f"
\f1 \uc0\u9989 
\f0  **Low Risk: No Heart Disease (Class 0)** \'97 Risk Probability: **\{prob*100:.2f\}%**")\
\
# TAB 2: EDA Charts\
with tab2:\
    st.subheader("Dataset Overview & Distributions")\
    e1, e2 = st.columns(2)\
    with e1:\
        fig1 = px.pie(df, names='target', title="Target Distribution (0 = Healthy, 1 = Heart Disease)",\
                      color='target', color_discrete_map=\{0: '#2ecc71', 1: '#e74c3c'\})\
        st.plotly_chart(fig1, use_container_width=True)\
    with e2:\
        fig2 = px.histogram(df, x='age', color='target', barmode='overlay',\
                            title="Age Distribution by Heart Disease Status",\
                            color_discrete_map=\{0: '#2ecc71', 1: '#e74c3c'\})\
        st.plotly_chart(fig2, use_container_width=True)\
\
    st.markdown("#### Feature Correlation Heatmap")\
    fig_corr = px.imshow(df.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r")\
    st.plotly_chart(fig_corr, use_container_width=True)\
\
# TAB 3: Model Comparison\
with tab3:\
    st.subheader("Benchmarking Classification Models (After PCA)")\
    melted = comparison_df.melt(id_vars='Model', var_name='Metric', value_name='Score')\
    fig_bar = px.bar(melted, x='Model', y='Score', color='Metric', barmode='group',\
                     title="Model Evaluation Metrics (Test Set)")\
    st.plotly_chart(fig_bar, use_container_width=True)\
    st.dataframe(comparison_df, use_container_width=True)}