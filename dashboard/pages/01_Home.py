import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
import joblib
import tensorflow as tf
import time

# Add utils to path
# Add project parent to path to support package imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.dirname(BASE_DIR))

from TA_PRESCRIPTIVE_MAINTENANCE.utils import physics_calculations as phys
# from TA_PRESCRIPTIVE_MAINTENANCE.utils import visualization as viz # Optional

st.set_page_config(layout="wide")

# --- CONFIG ---
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'data_with_features.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model_weights', 'lstm_best.h5')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'model_weights', 'scaler.pkl')
FMEA_PATH = os.path.join(BASE_DIR, 'docs', 'FMEA', 'FMEA_static.csv')

# --- CACHING ---
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        return df
    return None

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return tf.keras.models.load_model(MODEL_PATH)
        except:
            return None
    return None

@st.cache_resource
def load_scaler():
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH)
    return None

@st.cache_data
def load_fmea():
    if os.path.exists(FMEA_PATH):
        return pd.read_csv(FMEA_PATH)
    return pd.DataFrame()

# --- MAIN PAGE ---
# --- LOADING CSS & ASSETS ---
def local_css(file_name):
    with open(file_name) as f:
        v = f.read()
        st.markdown(f"<style>{v}</style>", unsafe_allow_html=True)

css_path = os.path.join(BASE_DIR, 'dashboard', 'assets', 'style.css')
if os.path.exists(css_path):
    local_css(css_path)

# --- HEADER SECTION ---
col_header_1, col_header_2, col_header_3 = st.columns([1, 4, 1])
with col_header_1:
    st.image(os.path.join(BASE_DIR, 'dashboard', 'assets', 'logo_its.png'), width=80)
with col_header_2:
    st.markdown("""
    <div style="text-align: center;">
        <h2 style="margin-bottom: 0;">Prescriptive Maintenance System</h2>
        <p style="color: #8b949e; margin-top: 0;">Asset: P-9011B (Amine Reflux Pump) | Area: JTB Pertamina</p>
    </div>
    """, unsafe_allow_html=True)
with col_header_3:
    st.image(os.path.join(BASE_DIR, 'dashboard', 'assets', 'logo_pertamina.png'), width=150)

st.divider()

# --- LOAD RESOURCES ---
df = load_data()
model = load_model()
scaler = load_scaler()
fmea = load_fmea()

if df is None:
    st.error("No data available. Please generate data first.")
    st.stop()

# --- SIDEBAR & TIMELINE ---
st.sidebar.markdown("### Simulation Control")
# Timeline Slider
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
selected_month = st.sidebar.select_slider("Simulation Timeline (2024)", options=months, value="Jan")

# Speed Control
sim_speed = st.sidebar.select_slider("Speed", options=[1, 2, 5, 10, 20], value=1)
if st.sidebar.button("▶ Start Simulation", type="primary"):
    st.session_state.is_running = True

if st.sidebar.button("⏸ Pause"):
    st.session_state.is_running = False

# Logic to find index based on month
month_map = {m: i+1 for i, m in enumerate(months)}
target_month = month_map[selected_month]
start_idx = df[df['Timestamp'].dt.month == target_month].index[0]

if 'curr_idx' not in st.session_state:
    st.session_state.curr_idx = start_idx

# Auto-increment
if st.session_state.get('is_running', False):
    time.sleep(1/sim_speed)
    st.session_state.curr_idx += 1
    if st.session_state.curr_idx >= len(df): st.session_state.curr_idx = 0
    st.rerun()

# --- INSTANT METRICS ---
current_row = df.iloc[st.session_state.curr_idx]
cur_idx = st.session_state.curr_idx

# Prediction Logic
if cur_idx > 96 and model is not None and scaler is not None:
    feature_cols = [
        '241-FIT-9011.PV', '241-PIT-9011A.PV', '241-PIT-9011B.PV', 
        '241-TIT-9011.PV', '241-TIT-9011A.PV', '241-VIT-9011.PV', 
        '241-II-9011.PV', '241-SE-9011.PV', 'Calc_Head', 
        'Calc_Efficiency', 'Calc_NPSH_Margin'
    ]
    valid_cols = [c for c in feature_cols if c in df.columns]
    
    if len(valid_cols) == len(feature_cols):
        seq = df.iloc[cur_idx-96:cur_idx][valid_cols].values
        seq_scaled = scaler.transform(seq)
        seq_reshaped = seq_scaled.reshape(1, 96, len(valid_cols))
        
        pred_probs = model.predict(seq_reshaped, verbose=0)[0]
        pred_class = np.argmax(pred_probs)
        confidence = np.max(pred_probs)
    else:
        pred_class = 0; confidence = 0.0
else:
    # Rule-based fallback
    vib = current_row['241-VIT-9011.PV']
    if vib > 4.5: pred_class = 1; confidence = 0.95
    elif current_row['Calc_NPSH_Margin'] < 0.5: pred_class = 3; confidence = 0.98
    elif current_row['241-PIT-9011B.PV'] < 2.0: pred_class = 2; confidence = 0.92
    else: pred_class = 0; confidence = 0.99

status_map = {0: "NORMAL", 1: "BEARING FAULT", 2: "SEAL LEAK", 3: "CAVITATION"}
color_map = {0: "#2ea043", 1: "#da3633", 2: "#d29922", 3: "#da3633"} # GitHub colors
status_icon = {0: "✅", 1: "⚠️", 2: "🔧", 3: "🌊"}

# Top Cards
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Vibration (mm/s)</div>
        <div class="metric-value" style="color: {str(color_map[1] if current_row['241-VIT-9011.PV'] > 4 else '#e0e0e0')}">
            {current_row['241-VIT-9011.PV']:.2f}
        </div>
        <div class="status-badge status-{'critical' if current_row['241-VIT-9011.PV'] > 4 else 'normal'}">
            {'Warning' if current_row['241-VIT-9011.PV'] > 4 else 'Normal'}
        </div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Head (m)</div>
        <div class="metric-value">{current_row['Calc_Head']:.1f}</div>
         <div class="status-badge status-normal">Stable</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Efficiency (%)</div>
        <div class="metric-value">{current_row['Calc_Efficiency']*100:.1f}%</div>
        <div class="metric-label">Target: >75%</div>
    </div>
    """, unsafe_allow_html=True)
with m4:
     st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Health Score</div>
        <div class="metric-value" style="color: {color_map[pred_class]}">
            {status_map[pred_class]}
        </div>
        <div class="metric-label">Conf: {confidence:.0%}</div>
    </div>
    """, unsafe_allow_html=True)

# --- MAIN LAYOUT (Charts & Analysis) ---
st.markdown("<br>", unsafe_allow_html=True)
col_main, col_side = st.columns([2, 1])

# 1. Main Chart Area
with col_main:
    st.subheader("Real-time Parameter Trends")
    # History buffer for plotting
    plot_buffer = 200
    start_plot = max(0, cur_idx - plot_buffer)
    df_plot = df.iloc[start_plot:cur_idx+1] 
    
    fig_vib = go.Figure()
    fig_vib.add_trace(go.Scatter(x=df_plot['Timestamp'], y=df_plot['241-VIT-9011.PV'], 
                                mode='lines', name='Vibration', line=dict(color='#58a6ff', width=2), fill='tozeroy', fillcolor='rgba(88, 166, 255, 0.1)'))
    fig_vib.add_hline(y=4.5, line_dash="dash", line_color="#da3633", annotation_text="Critical Limit")
    fig_vib.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10),
        height=350,
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='#30363d')
    )
    st.plotly_chart(fig_vib, use_container_width=True)

    # Performance Chart
    fig_perf = go.Figure()
    fig_perf.add_trace(go.Scatter(x=df_plot['Timestamp'], y=df_plot['Calc_Head'], name='Head', line=dict(color='#2ea043')))
    fig_perf.add_trace(go.Scatter(x=df_plot['Timestamp'], y=df_plot['Calc_Efficiency']*100, name='Eff %', yaxis='y2', line=dict(color='#d29922')))
    fig_perf.update_layout(
        title="Hydraulic Performance",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(t=30, b=10, l=10, r=10),
        yaxis=dict(title="Head (m)", showgrid=False),
        yaxis2=dict(title="Efficiency (%)", overlaying='y', side='right', showgrid=False),
        legend=dict(orientation="h", y=1.1)
    )
    st.plotly_chart(fig_perf, use_container_width=True)



# 2. Side Panel (AI Engine & Recommendation)
with col_side:
    st.subheader("Prescriptive AI Engine")
    
    # Alert Box
    if pred_class != 0:
        st.markdown(f"""
        <div style="background-color: rgba(218, 54, 51, 0.1); border: 1px solid #da3633; border-radius: 8px; padding: 15px; margin-bottom: 20px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 24px;">⚠️</span>
                <div>
                    <h4 style="margin: 0; color: #f85149;">ATTENTION REQUIRED</h4>
                    <p style="margin: 0; font-size: 14px;">{status_map[pred_class]} Detected</p>
                </div>
            </div>
            <p style="font-size: 12px; margin-top: 10px; color: #8b949e;">
                Vibration signature matches pattern for {status_map[pred_class]}. Probability: {confidence:.1%}
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Recommendations
        if pred_class == 1: rid = 'MEC-001'
        elif pred_class == 2: rid = 'SEA-001'
        elif pred_class == 3: rid = 'HYD-001'
        else: rid = None
            
        if rid:
            row = fmea[fmea['ID'] == rid]
            if not row.empty:
                rec_title = "Recommended Actions"
                rec_action = row.iloc[0]['Recommended Actions (Preventive)']
                presc_action = row.iloc[0]['Recommended Actions (Prescriptive)']
                
                st.markdown(f"""
                <div style="background-color: #161b22; border-radius: 8px; padding: 15px;">
                    <h5 style="color: #58a6ff; margin-top: 0;">🔧 {rec_title}</h5>
                    <ul style="font-size: 13px; padding-left: 20px; color: #e0e0e0;">
                        <li>{rec_action}</li>
                        <li><strong>Prescriptive:</strong> {presc_action}</li>
                    </ul>
                    <button style="width: 100%; background-color: #238636; color: white; border: none; padding: 8px; border-radius: 4px; cursor: pointer;">
                        Create Work Order
                    </button>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background-color: rgba(46, 160, 67, 0.1); border: 1px solid #2ea043; border-radius: 8px; padding: 15px;">
             <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 24px;">✅</span>
                <div>
                    <h4 style="margin: 0; color: #3fb950;">System Optimised</h4>
                    <p style="margin: 0; font-size: 14px;">No anomalies detected.</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 3. FMEA Table (Reference)
with st.expander("📚 FMEA Reference Table", expanded=False):
    st.dataframe(fmea, use_container_width=True)

# --- EVENT LOG ---
st.divider()
st.subheader("Event Log")
st.dataframe(df[df['Fault_Label'] != 0].tail(5), use_container_width=True)



