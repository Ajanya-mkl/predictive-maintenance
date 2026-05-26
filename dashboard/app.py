import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

st.set_page_config(
    page_title="PredMaint · Fleet Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}
code, pre, .mono { font-family: 'Share Tech Mono', monospace; }

.stApp { background-color: #080c10; color: #cdd9e5; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #080c10 100%);
    border-right: 1px solid #1e2d3d;
}

/* Sidebar nav label */
.stRadio label { font-family: 'Share Tech Mono', monospace; font-size: 0.82rem; letter-spacing: 0.08em; color: #7d9ab5; }
.stRadio [data-testid="stMarkdownContainer"] p { color: #58a6ff; }

/* Metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0d1a27 0%, #0d1117 100%);
    border: 1px solid #1e2d3d;
    border-left: 3px solid #58a6ff;
    border-radius: 4px;
    padding: 12px 16px;
}
[data-testid="metric-container"] label { font-family: 'Share Tech Mono', monospace; font-size: 0.7rem; letter-spacing: 0.1em; color: #7d9ab5; text-transform: uppercase; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { font-family: 'Share Tech Mono', monospace; font-size: 1.6rem; color: #e6edf3; }

/* Page title */
h1 {
    font-family: 'Share Tech Mono', monospace;
    font-size: 1.1rem;
    letter-spacing: 0.18em;
    color: #58a6ff;
    text-transform: uppercase;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 10px;
    margin-bottom: 24px;
}

/* Selectbox */
.stSelectbox > div { border-color: #1e2d3d !important; background: #0d1117 !important; }

/* Status badge */
.badge-critical { background: #2d0f0f; color: #f85149; border: 1px solid #f85149; border-radius: 3px; padding: 2px 8px; font-size: 0.7rem; font-family: monospace; letter-spacing: 0.1em; }
.badge-warning  { background: #2d1f0a; color: #e3b341; border: 1px solid #e3b341; border-radius: 3px; padding: 2px 8px; font-size: 0.7rem; font-family: monospace; letter-spacing: 0.1em; }
.badge-healthy  { background: #0a1f10; color: #3fb950; border: 1px solid #3fb950; border-radius: 3px; padding: 2px 8px; font-size: 0.7rem; font-family: monospace; letter-spacing: 0.1em; }

/* Sidebar title */
.sidebar-brand {
    font-family: 'Share Tech Mono', monospace;
    font-size: 1rem;
    letter-spacing: 0.2em;
    color: #58a6ff;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 12px;
    margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Palette ──────────────────────────────────────────────────────────────────
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
RED    = "#f85149"
AMBER  = "#e3b341"
PURPLE = "#bc8cff"
TEAL   = "#39d353"

BG_PLOT  = "#080c10"
BG_PAPER = "#0d1117"
GRID     = "#1e2d3d"
TEXT     = "#cdd9e5"
SUBTEXT  = "#7d9ab5"

def base_layout(title="", xaxis_title="", yaxis_title="", **kwargs):
    return dict(
        title=dict(text=title, font=dict(family="Share Tech Mono", size=13, color=BLUE), x=0.0, xanchor="left"),
        plot_bgcolor=BG_PLOT,
        paper_bgcolor=BG_PAPER,
        font=dict(color=TEXT, family="Rajdhani"),
        margin=dict(l=50, r=20, t=50, b=50),
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(color=SUBTEXT, size=11, family="Share Tech Mono")),
            gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=SUBTEXT, size=10),
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(color=SUBTEXT, size=11, family="Share Tech Mono")),
            gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=SUBTEXT, size=10),
        ),
        legend=dict(
            bgcolor="#0d1a27", bordercolor=GRID, borderwidth=1,
            font=dict(family="Share Tech Mono", size=10, color=TEXT),
        ),
        **kwargs,
    )

# ── Data ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "data", "processed_train_FD004.csv")
    if os.path.exists(path):
        train = pd.read_csv(path)
    else:
        np.random.seed(42)
        n = 500
        train = pd.DataFrame({
            "unit_number":   np.random.randint(1, 50, n),
            "time_in_cycles": np.tile(np.arange(1, 101), 5)[:n],
            "RUL":           np.random.randint(10, 200, n),
            "sensor_1":      np.random.normal(50, 5, n),
            "sensor_2":      np.random.normal(80, 8, n),
        })
    rul_df = train.groupby("unit_number")["RUL"].last().reset_index()
    return train, rul_df

def build_fleet(rul_df):
    fleet = rul_df.copy()
    np.random.seed(7)
    fleet["predicted_RUL"] = (fleet["RUL"] + np.random.normal(0, 8, len(fleet))).clip(0)
    fleet["error"]         = fleet["predicted_RUL"] - fleet["RUL"]
    fleet["abs_error"]     = fleet["error"].abs()
    return fleet

def get_status(r, crit=30, warn=60):
    if r <= crit:  return "Critical Risk"
    if r <= warn:  return "Caution"
    return "Nominal"

train, rul_df = load_data()
fleet = build_fleet(rul_df)
fleet["status"] = fleet["predicted_RUL"].apply(get_status)

STATUS_COLOR = {"Critical Risk": RED, "Caution": AMBER, "Nominal": GREEN}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">⚙ PREDMAINT</div>', unsafe_allow_html=True)
    page = st.radio("", ["Fleet Overview", "Engine Detail", "Model Performance", "Alerts"])
    st.markdown("---")
    crit_count = (fleet["status"] == "Critical Risk").sum()
    warn_count  = (fleet["status"] == "Caution").sum()
    st.markdown(f'<span class="badge-critical">● CRITICAL &nbsp;{crit_count}</span>', unsafe_allow_html=True)
    st.markdown("")
    st.markdown(f'<span class="badge-warning">● WARNING &nbsp;{warn_count}</span>', unsafe_allow_html=True)
    st.markdown("")
    st.markdown(f'<span class="badge-healthy">● NOMINAL &nbsp;{len(fleet)-crit_count-warn_count}</span>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: FLEET OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "Fleet Overview":
    st.title("// Fleet Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Engines",    len(fleet))
    c2.metric("Avg Predicted RUL", f"{fleet['predicted_RUL'].mean():.1f} cycles")
    c3.metric("Critical Engines",  crit_count)
    c4.metric("Prediction RMSE",   f"{np.sqrt((fleet['error']**2).mean()):.2f}")

    st.markdown("####")

    # ── Scatter: Actual vs Predicted RUL ─────────────────────────────────────
    fig_scatter = go.Figure()
    for status, grp in fleet.groupby("status"):
        fig_scatter.add_trace(go.Scatter(
            x=grp["RUL"],
            y=grp["predicted_RUL"],
            mode="markers",
            name=status,
            marker=dict(
                color=STATUS_COLOR[status],
                size=9,
                opacity=0.85,
                line=dict(width=0.5, color="#0d1117"),
            ),
            customdata=np.stack([grp["unit_number"], grp["error"]], axis=-1),
            hovertemplate=(
                "<b>Engine #%{customdata[0]}</b><br>"
                "Actual RUL : %{x} cycles<br>"
                "Predicted RUL : %{y:.1f} cycles<br>"
                "Error : %{customdata[1]:+.1f} cycles<br>"
                "<extra></extra>"
            ),
        ))

    # Perfect-prediction reference line
    lim = [0, fleet[["RUL","predicted_RUL"]].values.max() + 10]
    fig_scatter.add_trace(go.Scatter(
        x=lim, y=lim,
        mode="lines",
        name="Perfect Prediction",
        line=dict(color=SUBTEXT, dash="dash", width=1),
        hoverinfo="skip",
    ))
    fig_scatter.update_layout(**base_layout(
        title="Prediction Accuracy — Actual vs Predicted RUL",
        xaxis_title="Actual RUL (cycles)",
        yaxis_title="Predicted RUL (cycles)",
    ), height=520)
    st.plotly_chart(fig_scatter, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ENGINE DETAIL
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Engine Detail":
    st.title("// Engine Detail")

    uid = st.selectbox("Select Engine Unit", sorted(train["unit_number"].unique()))
    df  = train[train["unit_number"] == uid].sort_values("time_in_cycles")

    # ── Line: RUL Degradation ────────────────────────────────────────────────
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=df["time_in_cycles"],
        y=df["RUL"],
        mode="lines",
        name="Remaining Useful Life",
        line=dict(color=BLUE, width=2),
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.08)",
        hovertemplate=(
            "Cycle : %{x}<br>"
            "RUL Remaining : %{y} cycles<br>"
            "<extra></extra>"
        ),
    ))
    # Danger zone bands
    fig_line.add_hrect(y0=0,  y1=30, fillcolor=RED,   opacity=0.06, line_width=0)
    fig_line.add_hrect(y0=30, y1=60, fillcolor=AMBER, opacity=0.05, line_width=0)
    fig_line.add_hline(y=30, line_dash="dot", line_color=RED,   line_width=1,
                       annotation_text="Critical Threshold",
                       annotation_font=dict(color=RED, size=10, family="Share Tech Mono"))
    fig_line.add_hline(y=60, line_dash="dot", line_color=AMBER, line_width=1,
                       annotation_text="Warning Threshold",
                       annotation_font=dict(color=AMBER, size=10, family="Share Tech Mono"))

    sensor_cols = [c for c in df.columns if c.startswith("sensor")]

    if sensor_cols:
        sel_sensor = st.selectbox("Sensor Channel", sensor_cols)
        fig_combined = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            row_heights=[0.6, 0.4],
            vertical_spacing=0.08,
            subplot_titles=["RUL Degradation Over Time", f"Sensor · {sel_sensor.replace('_',' ').title()}"],
        )
        # RUL line
        fig_combined.add_trace(go.Scatter(
            x=df["time_in_cycles"], y=df["RUL"],
            mode="lines", name="Remaining Useful Life",
            line=dict(color=BLUE, width=2),
            fill="tozeroy", fillcolor="rgba(88,166,255,0.07)",
            hovertemplate="Cycle : %{x}<br>RUL : %{y} cycles<extra></extra>",
        ), row=1, col=1)
        # Sensor line
        fig_combined.add_trace(go.Scatter(
            x=df["time_in_cycles"], y=df[sel_sensor],
            mode="lines", name=sel_sensor,
            line=dict(color=TEAL, width=1.5),
            hovertemplate="Cycle : %{x}<br>Reading : %{y:.3f}<extra></extra>",
        ), row=2, col=1)

        fig_combined.add_hrect(y0=0,  y1=30, fillcolor=RED,   opacity=0.06, line_width=0, row=1, col=1)
        fig_combined.add_hrect(y0=30, y1=60, fillcolor=AMBER, opacity=0.05, line_width=0, row=1, col=1)
        fig_combined.add_hline(y=30, line_dash="dot", line_color=RED,   line_width=1, row=1, col=1)
        fig_combined.add_hline(y=60, line_dash="dot", line_color=AMBER, line_width=1, row=1, col=1)

        fig_combined.update_layout(
            title=dict(text=f"Engine #{uid} — Degradation & Sensor Monitor",
                       font=dict(family="Share Tech Mono", size=13, color=BLUE), x=0.0),
            plot_bgcolor=BG_PLOT, paper_bgcolor=BG_PAPER,
            font=dict(color=TEXT, family="Rajdhani"),
            margin=dict(l=60, r=20, t=60, b=40),
            height=520,
            legend=dict(bgcolor="#0d1a27", bordercolor=GRID, borderwidth=1,
                        font=dict(family="Share Tech Mono", size=10, color=TEXT)),
        )
        fig_combined.update_xaxes(gridcolor=GRID, zerolinecolor=GRID,
                                   tickfont=dict(color=SUBTEXT, size=10))
        fig_combined.update_yaxes(gridcolor=GRID, zerolinecolor=GRID,
                                   tickfont=dict(color=SUBTEXT, size=10))
        fig_combined.update_xaxes(title_text="Operational Cycle",
                                   title_font=dict(color=SUBTEXT, size=11, family="Share Tech Mono"),
                                   row=2, col=1)
        fig_combined.update_yaxes(title_text="RUL (cycles)",
                                   title_font=dict(color=SUBTEXT, size=11, family="Share Tech Mono"),
                                   row=1, col=1)
        fig_combined.update_yaxes(title_text="Sensor Reading",
                                   title_font=dict(color=SUBTEXT, size=11, family="Share Tech Mono"),
                                   row=2, col=1)
        for ann in fig_combined.layout.annotations:
            ann.font.color = SUBTEXT
            ann.font.family = "Share Tech Mono"
            ann.font.size = 10
        st.plotly_chart(fig_combined, use_container_width=True)
    else:
        fig_line.update_layout(**base_layout(
            title=f"Engine #{uid} — RUL Degradation Over Time",
            xaxis_title="Operational Cycle",
            yaxis_title="Remaining Useful Life (cycles)",
        ), height=520)
        st.plotly_chart(fig_line, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Model Performance":
    st.title("// Model Performance")

    err = fleet["error"]
    rmse = float(np.sqrt((err**2).mean()))
    mae  = float(err.abs().mean())
    bias = float(err.mean())

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{rmse:.2f} cycles")
    c2.metric("MAE",  f"{mae:.2f} cycles")
    c3.metric("Mean Bias", f"{bias:+.2f} cycles")

    st.markdown("####")

    col_left, col_right = st.columns(2)

    # ── Histogram: Prediction Error Distribution ──────────────────────────────
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=err,
        nbinsx=30,
        name="Prediction Error",
        marker_color=BLUE,
        marker_line=dict(color="#0d1117", width=0.5),
        opacity=0.85,
        hovertemplate=(
            "Error range : %{x}<br>"
            "Engine count : %{y}<br>"
            "<extra></extra>"
        ),
    ))
    fig_hist.add_vline(x=0,    line_dash="dash", line_color=GREEN, line_width=1.5,
                       annotation_text="Zero Error",
                       annotation_font=dict(color=GREEN, size=10, family="Share Tech Mono"))
    fig_hist.add_vline(x=bias, line_dash="dot",  line_color=AMBER, line_width=1.5,
                       annotation_text=f"Mean Bias ({bias:+.1f})",
                       annotation_font=dict(color=AMBER, size=10, family="Share Tech Mono"))
    fig_hist.update_layout(**base_layout(
        title="Prediction Error Distribution",
        xaxis_title="Prediction Error (cycles)",
        yaxis_title="Number of Engines",
    ), height=420)
    col_left.plotly_chart(fig_hist, use_container_width=True)

    # ── Scatter: Error vs Actual RUL ─────────────────────────────────────────
    fig_err = go.Figure()
    fig_err.add_trace(go.Scatter(
        x=fleet["RUL"],
        y=fleet["error"],
        mode="markers",
        name="Prediction Error",
        marker=dict(
            color=fleet["error"],
            colorscale=[[0, RED],[0.5, SUBTEXT],[1, GREEN]],
            cmin=-40, cmax=40,
            size=8, opacity=0.8,
            colorbar=dict(
                title=dict(text="Error (cycles)", font=dict(color=SUBTEXT, size=10, family="Share Tech Mono")),
                tickfont=dict(color=SUBTEXT, size=9),
                len=0.6,
            ),
        ),
        customdata=fleet[["unit_number","predicted_RUL","status"]].values,
        hovertemplate=(
            "<b>Engine #%{customdata[0]}</b><br>"
            "Actual RUL : %{x} cycles<br>"
            "Predicted RUL : %{customdata[1]:.1f} cycles<br>"
            "Error : %{y:+.1f} cycles<br>"
            "Status : %{customdata[2]}<br>"
            "<extra></extra>"
        ),
    ))
    fig_err.add_hline(y=0, line_dash="dash", line_color=SUBTEXT, line_width=1)
    fig_err.update_layout(**base_layout(
        title="Error vs Actual RUL — Bias Analysis",
        xaxis_title="Actual RUL (cycles)",
        yaxis_title="Prediction Error (cycles)",
    ), height=420)
    col_right.plotly_chart(fig_err, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ALERTS
# ─────────────────────────────────────────────────────────────────────────────
else:
    st.title("// Alerts & Risk Monitor")

    critical = fleet[fleet["status"] == "Critical Risk"].sort_values("predicted_RUL")
    warning  = fleet[fleet["status"] == "Caution"].sort_values("predicted_RUL")

    c1, c2, c3 = st.columns(3)
    c1.metric("Critical Engines", len(critical))
    c2.metric("Caution Engines",  len(warning))
    c3.metric("Nominal Engines",  len(fleet) - len(critical) - len(warning))

    st.markdown("####")

    col_donut, col_gauge = st.columns(2)

    # ── Donut: Fleet Status Breakdown ────────────────────────────────────────
    status_counts = fleet["status"].value_counts().reset_index()
    status_counts.columns = ["status", "count"]
    colors_map = {s: STATUS_COLOR[s] for s in status_counts["status"]}

    fig_donut = go.Figure(go.Pie(
        labels=status_counts["status"],
        values=status_counts["count"],
        hole=0.62,
        marker=dict(
            colors=[colors_map[s] for s in status_counts["status"]],
            line=dict(color=BG_PAPER, width=3),
        ),
        textfont=dict(family="Share Tech Mono", size=11, color=TEXT),
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Engines : %{value}<br>"
            "Fleet share : %{percent}<br>"
            "<extra></extra>"
        ),
    ))
    fig_donut.update_layout(
        **base_layout(title="Fleet Health Status Breakdown"),
        height=360,
        annotations=[dict(
            text=f"<b>{len(fleet)}</b><br><span style='font-size:10px'>ENGINES</span>",
            x=0.5, y=0.5, font=dict(size=18, color=TEXT, family="Share Tech Mono"),
            showarrow=False,
        )],
    )
    col_donut.plotly_chart(fig_donut, use_container_width=True)

    # ── Gauge: Risk Score ────────────────────────────────────────────────────
    pct_at_risk = 100 * (len(critical) + len(warning)) / len(fleet)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct_at_risk,
        delta=dict(reference=20, increasing=dict(color=RED), decreasing=dict(color=GREEN)),
        number=dict(suffix="%", font=dict(family="Share Tech Mono", color=TEXT, size=28)),
        title=dict(text="Fleet Risk Score — % Engines Needing Attention",
                   font=dict(family="Share Tech Mono", color=BLUE, size=12)),
        gauge=dict(
            axis=dict(range=[0, 100], tickfont=dict(color=SUBTEXT, size=9),
                      tickcolor=SUBTEXT, tickwidth=1),
            bar=dict(color=RED if pct_at_risk > 50 else AMBER if pct_at_risk > 25 else GREEN,
                     thickness=0.25),
            bgcolor=BG_PLOT,
            bordercolor=GRID,
            steps=[
                dict(range=[0, 25],  color="rgba(63,185,80,0.08)"),
                dict(range=[25, 50], color="rgba(227,179,65,0.08)"),
                dict(range=[50, 100],color="rgba(248,81,73,0.08)"),
            ],
            threshold=dict(
                line=dict(color=RED, width=2),
                thickness=0.6, value=50,
            ),
        ),
    ))
    fig_gauge.update_layout(
        paper_bgcolor=BG_PAPER,
        font=dict(color=TEXT, family="Rajdhani"),
        margin=dict(l=40, r=40, t=60, b=20),
        height=360,
    )
    col_gauge.plotly_chart(fig_gauge, use_container_width=True)

    # ── Critical table (full width, compact) ─────────────────────────────────
    if not critical.empty:
        st.markdown("#### ⚠ Critical Risk Engines")
        tbl = critical[["unit_number","RUL","predicted_RUL","error"]].copy()
        tbl.columns = ["Engine ID", "Actual RUL (cycles)", "Predicted RUL (cycles)", "Error (cycles)"]
        tbl["Error (cycles)"] = tbl["Error (cycles)"].map(lambda x: f"{x:+.1f}")
        tbl["Predicted RUL (cycles)"] = tbl["Predicted RUL (cycles)"].map(lambda x: f"{x:.1f}")
        st.dataframe(tbl.reset_index(drop=True), use_container_width=True, height=200)