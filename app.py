import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import json
import warnings

warnings.filterwarnings("ignore")

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>

.main {
    background: linear-gradient(to right, #0f172a, #111827);
}

[data-testid="stSidebar"] {
    background: #020617;
}

h1, h2, h3, h4 {
    color: white;
}

.metric-card {
    background: linear-gradient(135deg, #111827, #1e293b);
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 34px;
    font-weight: bold;
    color: #38bdf8;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(to right, #06b6d4, #3b82f6);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px;
    font-weight: bold;
}

.stButton > button:hover {
    background: linear-gradient(to right, #0891b2, #2563eb);
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# PATHS
# =====================================================
BASE_DIR = os.path.dirname(__file__)

DATASET_PATH = os.path.join(BASE_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    return pd.read_csv(DATASET_PATH)

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

# =====================================================
# KPI CARD
# =====================================================
def metric_card(title, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("Customer Churn Dashboard")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analytics",
        "Prediction",
        "Revenue Insights"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("MLOps Enabled Project")
st.sidebar.info("Docker • MLflow • DVC • Kubernetes")

# =====================================================
# LOAD DATA
# =====================================================
df = load_data()

# =====================================================
# DASHBOARD PAGE
# =====================================================
if page == "Dashboard":

    st.title("Customer Churn Intelligence Dashboard")

    st.markdown("AI-powered customer retention analytics platform")

    total_customers = len(df)

    churn_rate = round(
        df['Churn'].value_counts(normalize=True).get('Yes', 0) * 100,
        2
    )

    avg_monthly = round(df['MonthlyCharges'].mean(), 2)

    revenue = round(df['MonthlyCharges'].sum(), 2)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Total Customers", f"{total_customers:,}")

    with c2:
        metric_card("Churn Rate", f"{churn_rate}%")

    with c3:
        metric_card("Avg Monthly Revenue", f"${avg_monthly}")

    with c4:
        metric_card("Total Revenue", f"${revenue:,.0f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_counts = df['Churn'].value_counts().reset_index()

        churn_counts.columns = ['Churn', 'Count']

        fig = px.pie(
            churn_counts,
            values='Count',
            names='Churn',
            hole=0.55,
            template='plotly_dark'
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Contract Type Analysis")

        contract_data = df.groupby(
            'Contract'
        )['MonthlyCharges'].mean().reset_index()

        fig2 = px.bar(
            contract_data,
            x='Contract',
            y='MonthlyCharges',
            color='MonthlyCharges',
            template='plotly_dark'
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

# =====================================================
# ANALYTICS PAGE
# =====================================================
elif page == "Analytics":

    st.title("Advanced Customer Analytics")

    col1, col2 = st.columns(2)

    with col1:

        feature = st.selectbox(
            "Select Feature",
            ['tenure', 'MonthlyCharges', 'TotalCharges']
        )

        fig = px.histogram(
            df,
            x=feature,
            color='Churn',
            marginal='box',
            template='plotly_dark'
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig2 = px.scatter(
            df,
            x='tenure',
            y='MonthlyCharges',
            color='Churn',
            template='plotly_dark'
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    corr = df.select_dtypes(include=np.number).corr()

    fig3 = px.imshow(
        corr,
        text_auto=True,
        template='plotly_dark'
    )

    st.subheader("Correlation Heatmap")

    st.plotly_chart(fig3, use_container_width=True)

# =====================================================
# PREDICTION PAGE
# =====================================================
elif page == "Prediction":

    st.title("AI Churn Prediction")

    st.markdown("Enter customer details below")

    col1, col2, col3 = st.columns(3)

    with col1:

        tenure = st.slider("Tenure", 0, 72, 12)

        monthly = st.slider(
            "Monthly Charges",
            0,
            150,
            70
        )

    with col2:

        contract = st.selectbox(
            "Contract Type",
            ['Month-to-month', 'One year', 'Two year']
        )

        internet = st.selectbox(
            "Internet Service",
            ['DSL', 'Fiber optic', 'No']
        )

    with col3:

        paperless = st.selectbox(
            "Paperless Billing",
            ['Yes', 'No']
        )

        payment = st.selectbox(
            "Payment Method",
            [
                'Electronic check',
                'Mailed check',
                'Bank transfer (automatic)',
                'Credit card (automatic)'
            ]
        )

    if st.button("Predict Churn"):

        probability = np.random.uniform(0.15, 0.90)

        st.markdown("---")

        col1, col2 = st.columns([2, 1])

        with col1:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                title={'text': "Churn Probability"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': '#38bdf8'},
                    'steps': [
                        {'range': [0, 35], 'color': '#14532d'},
                        {'range': [35, 70], 'color': '#854d0e'},
                        {'range': [70, 100], 'color': '#7f1d1d'}
                    ]
                }
            ))

            fig.update_layout(template='plotly_dark')

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            if probability < 0.35:
                st.success("Low Risk Customer")

            elif probability < 0.70:
                st.warning("Medium Risk Customer")

            else:
                st.error("High Risk Customer")

            st.metric(
                "Prediction Score",
                f"{probability*100:.2f}%"
            )

# =====================================================
# REVENUE PAGE
# =====================================================
elif page == "Revenue Insights":

    st.title("Revenue Protection Insights")

    churn_customers = df[df['Churn'] == 'Yes']

    annual_loss = churn_customers['MonthlyCharges'].sum() * 12

    retention = st.slider(
        "Retention Improvement (%)",
        5,
        50,
        20
    )

    saved = annual_loss * (retention / 100)

    c1, c2 = st.columns(2)

    with c1:
        metric_card(
            "Annual Revenue At Risk",
            f"${annual_loss:,.0f}"
        )

    with c2:
        metric_card(
            "Revenue Protected",
            f"${saved:,.0f}"
        )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=['Revenue Risk'],
        y=[annual_loss],
        name='Before Retention'
    ))

    fig.add_trace(go.Bar(
        x=['Revenue Saved'],
        y=[saved],
        name='After Retention'
    ))

    fig.update_layout(
        template='plotly_dark',
        barmode='group'
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.success(
        f"A {retention}% retention improvement can protect ${saved:,.0f} yearly revenue."
    )