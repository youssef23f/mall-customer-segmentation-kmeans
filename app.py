import joblib
import pandas as pd
import streamlit as st

# إعدادات الصفحة
st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    page_icon="📊",
    layout="centered",
)

# تنسيق الألوان والعناصر
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1E293B;
    }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #0284C7 0%, #0D9488 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1rem;
    }
    div.stButton > button:first-child:hover {
        filter: brightness(1.08);
        color: #FFFFFF;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetric"] label {
        color: #38BDF8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler


model, scaler = load_artifacts()

# الشريط الجانبي (Sidebar) - عناوين فقط تفتح عند الضغط
with st.sidebar:
    st.header("Navigation")

    with st.expander("Info"):
        st.markdown(
            "This project segments mall customers into behavioral groups using "
            "unsupervised machine learning based on their income, spending score, and age."
        )

    with st.expander("Data Model"):
        st.markdown(
            """
            * **Algorithm:** K-Means Clustering
            * **Clusters (K):** 6
            * **Scaler:** StandardScaler
            * **Saved Artifacts:** `model.joblib`, `scaler.joblib`
            """
        )

    with st.expander("Input Features"):
        st.markdown(
            """
            * **Annual Income (k$)**
            * **Spending Score (1-100)**
            * **Age**
            """
        )

# العنوان والوصف الرئيسي
st.title("Customer Segmentation App")
st.caption("Predict customer cluster using a pre-trained K-Means model (K = 6)")
st.divider()

# إدخال البيانات
st.subheader("Enter Customer Features")

col1, col2, col3 = st.columns(3)

with col1:
    annual_income = st.number_input(
        "Annual Income (k$)",
        min_value=0.0,
        max_value=300.0,
        value=34.0,
        step=1.0,
    )

with col2:
    spending_score = st.number_input(
        "Spending Score (1-100)",
        min_value=1.0,
        max_value=100.0,
        value=22.0,
        step=1.0,
    )

with col3:
    age = st.number_input(
        "Age",
        min_value=10,
        max_value=120,
        value=22,
        step=1,
    )

st.write("")
predict_clicked = st.button("Predict Cluster", type="primary", use_container_width=True)

# التنبؤ وعرض النتيجة
if predict_clicked:
    columns = ["Annual Income (k$)", "Spending Score (1-100)", "Age"]
    input_df = pd.DataFrame([[annual_income, spending_score, age]], columns=columns)

    input_scaled = scaler.transform(input_df)
    cluster_id = int(model.predict(input_scaled)[0])

    st.divider()
    st.subheader("Prediction Result")
    st.success(f"Assigned Segment: **Cluster {cluster_id}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cluster", f"#{cluster_id}")
    m2.metric("Annual Income", f"{annual_income:.1f} k$")
    m3.metric("Spending Score", f"{spending_score:.0f} / 100")
    m4.metric("Age", f"{age} yrs")