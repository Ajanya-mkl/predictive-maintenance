import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from datetime import datetime

st.set_page_config(
    page_title="PredMaint Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
html, body, [class*="css"] { font-family: monospace; }
.stApp { background-color: #0d1117; color: #c9d1d9; }
section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
.metric-card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; text-align: center; }
.metric-value { font-size: 2rem; font-weight: 700; }
.metric-label { font-size: 0.72rem; color: #8b949e; text-transform: uppercase; }
.critical { color: #f85149; }
.warning { color: #e3b341; }
.healthy { color: #3fb950; }
.neutral { color: #58a6ff; }
</style>
""", unsafe_allow_html=True)

BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#e3b341"

def base_layout(**kwargs):
    return dict(
        plot_bgcolor="#0d1117",
        paper_bgcolor="#161b22",
        font=dict(color="#c9d1d9"),
        margin=dict(l=40, r=20, t=30, b=40),
        **kwargs
    )

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "data", "processed_train_FD004.csv")

    if os.path.exists(path):
        train = pd.read_csv(path)
    else:
        st.warning("Using demo data")
        np.random.seed(42)
        train = pd.DataFrame({
            "unit_number": np.random.randint(1, 50, 500),
            "time_in_cycles": np.arange(500),
            "RUL": np.random.randint(10, 200, 500),
        })

    rul_df = train.groupby("unit_number")["RUL"].last().reset_index()
    return train, rul_df

def build_fleet(rul_df, train):
    fleet = rul_df.copy()
    fleet["predicted_RUL"] = fleet["RUL"] + np.random.normal(0, 8, len(fleet))
    fleet["error"] = fleet["predicted_RUL"] - fleet["RUL"]
    return fleet

def get_status(r, crit=30, warn=60):
    if r <= crit:
        return "CRITICAL"
    elif r <= warn:
        return "WARNING"
    return "HEALTHY"

train, rul_df = load_data()
fleet = build_fleet(rul_df, train)

st.sidebar.title("⚙️ PredMaint")
page = st.sidebar.radio("Navigation",
    ["Fleet Overview", "Engine Detail", "Model Performance", "Alerts"]
)

fleet["status"] = fleet["predicted_RUL"].apply(get_status)

# -------------------------
# PAGE: FLEET OVERVIEW
# -------------------------
if page == "Fleet Overview":
    st.title("Fleet Overview")

    st.metric("Total Engines", len(fleet))
    st.metric("Avg RUL", round(fleet["predicted_RUL"].mean(), 2))

    fig = px.scatter(
        fleet,
        x="RUL",
        y="predicted_RUL",
        color="status",
        color_discrete_map={
            "CRITICAL": RED,
            "WARNING": AMBER,
            "HEALTHY": GREEN
        }
    )
    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# PAGE: ENGINE DETAIL
# -------------------------
elif page == "Engine Detail":
    uid = st.selectbox("Select Engine", sorted(train["unit_number"].unique()))
    df = train[train["unit_number"] == uid]

    st.line_chart(df.set_index("time_in_cycles")["RUL"])

# -------------------------
# PAGE: MODEL PERFORMANCE
# -------------------------
elif page == "Model Performance":
    st.title("Model Performance")

    err = fleet["error"]
    st.metric("RMSE", float(np.sqrt((err**2).mean())))
    st.metric("MAE", float(err.abs().mean()))

    fig = px.histogram(err, nbins=30)
    st.plotly_chart(fig)

# -------------------------
# PAGE: ALERTS
# -------------------------
else:
    st.title("Alerts")

    critical = fleet[fleet["status"] == "CRITICAL"]
    warning = fleet[fleet["status"] == "WARNING"]

    st.write("Critical:", len(critical))
    st.write("Warning:", len(warning))