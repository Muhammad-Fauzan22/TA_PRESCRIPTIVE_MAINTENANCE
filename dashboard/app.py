import streamlit as st
import os

st.set_page_config(
    page_title="Prescriptive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
def local_css(file_name):
    with open(file_name) as f:
        v = f.read()
        st.markdown(f"<style>{v}</style>", unsafe_allow_html=True)

# Load CSS if exists
css_path = os.path.join(os.path.dirname(__file__), 'assets', 'style.css')
if os.path.exists(css_path):
    local_css(css_path)

st.title("Prescriptive Maintenance Dashboard")
st.sidebar.image(os.path.join(os.path.dirname(__file__), 'assets', 'logo_its.png'), caption="ITS Surabaya | Pertamina EP", use_container_width=True)

st.sidebar.success("Select a page above.")

st.markdown("""
## Welcome to the Prescriptive Maintenance System
**Case Study**: Centrifugal Pump P-9011B (Amine Reflux)

This system provides:
- **Real-time Monitoring**: 8 Key Critical Parameters
- **Predictive Analytics**: LSTM-based Anomaly Detection
- **Prescriptive Maintenance**: Dynamic FMEA Recommendations

---
### System Status
""")

# Quick Status Check
data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed', 'data_with_features.csv')
if os.path.exists(data_path):
    st.success("✅ Data Source Connected")
else:
    st.warning("⚠️ Data Source Not Found. Please run Data Generation.")
    
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model_weights', 'lstm_best.h5')
if os.path.exists(model_path):
    st.success("✅ AI Model Loaded")
else:
    st.warning("⚠️ AI Model Not Trained")

st.info("Navigate to **01_Home** to see the dashboard.")
