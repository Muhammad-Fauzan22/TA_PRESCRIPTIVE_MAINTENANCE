import streamlit as st
import os

# --- STYLE ---
def local_css(file_name):
    with open(file_name) as f:
        v = f.read()
        st.markdown(f"<style>{v}</style>", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
css_path = os.path.join(BASE_DIR, 'dashboard', 'assets', 'style.css')
if os.path.exists(css_path):
    local_css(css_path)

st.title("About Project")

st.markdown("""
### TA Prescriptive Maintenance
**Title**: Development of Prescriptive Maintenance System for Centrifugal Pump P-9011B using Deep Learning and Dynamic FMEA.

**Author**: Fauzan
**Institution**: ITS Surabaya

#### System Architecture
1. **Data Layer**: PI Historian (Process Parameters) + Vibration Data
2. **Physics Layer**: Physics-informed feature engineering (Head, Eff, NPSH)
3. **AI Layer**: LSTM Autoencoder/Classifier for Anomaly Detection
4. **Knowledge Layer**: Dynamic FMEA for root cause logic
5. **Presentation**: Streamlit Dashboard

#### Technology Stack
- Python 3.10+
- Tensorflow / Keras
- Streamlit
- Plotly
""")
