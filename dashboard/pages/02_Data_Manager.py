import streamlit as st
import pandas as pd
import os
import sys

# Add utils to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(BASE_DIR)

# --- STYLE ---
def local_css(file_name):
    with open(file_name) as f:
        v = f.read()
        st.markdown(f"<style>{v}</style>", unsafe_allow_html=True)

css_path = os.path.join(BASE_DIR, 'dashboard', 'assets', 'style.css')
if os.path.exists(css_path):
    local_css(css_path)

st.title("Data Manager")

tab1, tab2, tab3 = st.tabs(["Processed Data", "Raw Historian", "Vibration Metadata"])

with tab1:
    fpath = os.path.join(DATA_DIR, 'processed', 'data_with_features.csv')
    if os.path.exists(fpath):
        df = pd.read_csv(fpath)
        st.write(f"**Shape**: {df.shape}")
        st.dataframe(df.head(100))
        
        st.download_button("Download Processed CSV", df.to_csv(index=False), "processed_data.csv")
    else:
        st.error(f"File not found: {fpath}")

with tab2:
    fpath = os.path.join(DATA_DIR, 'synthetic', 'PI_Historian_P9011B_2024_Raw_Perfect.csv')
    if os.path.exists(fpath):
        # Load only first 1000 rows to avoid memory issue
        df = pd.read_csv(fpath, nrows=1000)
        st.write("Showing first 1000 rows.")
        st.dataframe(df)
    else:
        st.error("Raw Historian Data not found.")

with tab3:
    fpath = os.path.join(DATA_DIR, 'synthetic', 'raw_vibration', 'metadata_vibration.csv')
    if os.path.exists(fpath):
        df = pd.read_csv(fpath)
        st.dataframe(df)
    else:
        st.error("Vibration Metadata not found.")
