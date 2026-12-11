import time
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from model import step_true_plant, pinn_predict_horizon, optimize_controls

st.set_page_config(page_title="ReactorPilot AI | CSTR Digital Twin", layout="wide")

st.title("ReactorPilot AI: Real-Time CSTR Digital Twin & Optimizer")
st.caption("Physics-Informed Neural Network (PINN) + Nonlinear Yield & Thermal Runaway Control")

# Initialize persistent plant state
if "history" not in st.session_state:
    st.session_state.history = {
        "t": [0.0], "T_true": [350.0], "CA_true": [0.5], "CB_true": [0.5], "Tc": [300.0], "q": [100.0]
    }

# Sidebar Controls
st.sidebar.header("1. Plant Disturbances & Safety")
T0_dist = st.sidebar.slider("Feed Temperature T0 (K) [Disturbance]", 340.0, 375.0, 350.0, 1.0)
T_max = st.sidebar.slider("Thermal Runaway Limit T_max (K)", 375.0, 415.0, 395.0, 1.0)
auto_pilot = st.sidebar.toggle("AI Auto-Pilot Optimizer", value=True)
live_stream = st.sidebar.toggle("Auto-Stream Plant (Live Loop)", value=False)

st.sidebar.header("2. Manual Actuator Overrides")
q_manual = st.sidebar.slider("Feed Flow Rate q (L/min)", 80.0, 120.0, 100.0, 1.0, disabled=auto_pilot)
Tc_manual = st.sidebar.slider("Coolant Jacket Temp Tc (K)", 290.0, 315.0, 300.0, 0.5, disabled=auto_pilot)

col_btn1, col_btn2 = st.sidebar.columns(2)
step_clicked = col_btn1.button("Step +0.25m", type="primary", use_container_width=True)
reset_clicked = col_btn2.button("Reset", use_container_width=True)

if reset_clicked:
    st.session_state.history = {
        "t": [0.0], "T_true": [350.0], "CA_true": [0.5], "CB_true": [0.5], "Tc": [300.0], "q": [100.0]
    }
    st.rerun()

h = st.session_state.history
ca_curr, T_curr, t_curr = h["CA_true"][-1], h["T_true"][-1], h["t"][-1]

# Compute optimal or manual setpoints
if auto_pilot:
    opt = optimize_controls(ca_curr, T_curr, T0_dist, T_max=T_max)
    q_active, Tc_active = opt["q_opt"], opt["Tc_opt"]
else:
    q_active, Tc_active = q_manual, Tc_manual
    opt = None

# Advance plant state on manual step or live stream
if step_clicked or live_stream:
    ca_next, T_next = step_true_plant(ca_curr, T_curr, T0_dist, q_active, Tc_active, dt=0.25)
    if len(h["t"]) >= 120:
        for key in h:
            h[key].pop(0)
    h["t"].append(round(t_curr + 0.25, 2))
    h["T_true"].append(T_next)
    h["CA_true"].append(ca_next)
    h["CB_true"].append(round(1.0 - ca_next, 4))
    h["Tc"].append(Tc_active)
    h["q"].append(q_active)
    if step_clicked:
        st.rerun()

# Safety Status Banner
if T_curr >= T_max:
    st.error(f"CRITICAL ALARM: Thermal Runaway! Reactor Temperature ({T_curr:.1f} K) exceeded safety limit ({T_max} K).")
elif T_curr >= T_max - 10.0:
    st.warning(f"WARNING: Approaching Thermal Limit ({T_curr:.1f} K / {T_max} K).")
else:
    st.success(f"NOMINAL OPERATION: Reactor stable at {T_curr:.1f} K | Conversion: {(1.0 - ca_curr)*100:.1f}%")

# Top KPI Cards
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Reactor Temp T", f"{T_curr:.2f} K", delta=f"{T_curr - T_max:.1f} K margin", delta_color="normal")
m2.metric("Product Yield CB", f"{1.0 - ca_curr:.3f} mol/L")
m3.metric("Optimal Coolant Tc", f"{Tc_active:.2f} K")
m4.metric("Optimal Flow q", f"{q_active:.1f} L/min")
m5.metric("PINN Latency", f"{opt['solve_time_ms']} ms" if opt else "Manual")

# PINN 5-Minute Lookahead Forecast
t_fut, ca_fut, T_fut = pinn_predict_horizon(ca_curr, T_curr, T0_dist, q_active, Tc_active, horizon=5.0)
t_fut_shifted = [t_curr + dt for dt in t_fut]
cb_fut = [round(1.0 - c, 4) for c in ca_fut]

# Dual Subplots: Temperature + Product Yield
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
    subplot_titles=("Reactor Temperature T (K) & 5-Min PINN Lookahead", "Product Concentration CB (mol/L)")
)

fig.add_trace(go.Scatter(x=h["t"], y=h["T_true"], mode="lines+markers", name="Measured T (K)", line=dict(color="#1f77b4", width=3)), row=1, col=1)
fig.add_trace(go.Scatter(x=t_fut_shifted, y=T_fut, mode="lines", name="PINN Forecast T (K)", line=dict(color="#2ca02c", dash="dash", width=2.5)), row=1, col=1)
fig.add_hline(y=T_max, line_dash="dot", line_color="red", annotation_text=f"Limit ({T_max} K)", row=1, col=1)

fig.add_trace(go.Scatter(x=h["t"], y=h["CB_true"], mode="lines+markers", name="Measured Yield CB", line=dict(color="#ff7f0e", width=3)), row=2, col=1)
fig.add_trace(go.Scatter(x=t_fut_shifted, y=cb_fut, mode="lines", name="PINN Forecast CB", line=dict(color="#9467bd", dash="dash", width=2.5)), row=2, col=1)

fig.update_layout(height=540, margin=dict(l=20, r=20, t=40, b=20), hovermode="x unified")
fig.update_yaxes(title_text="Temp (K)", row=1, col=1)
fig.update_yaxes(title_text="CB (mol/L)", range=[0, 1.05], row=2, col=1)
fig.update_xaxes(title_text="Time (min)", row=2, col=1)

st.plotly_chart(fig, use_container_width=True)

if live_stream:
    time.sleep(0.4)
    st.rerun()
