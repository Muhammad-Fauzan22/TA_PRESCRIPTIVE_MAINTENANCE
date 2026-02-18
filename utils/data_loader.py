"""
data_loader.py

Utility for loading dataset files.
"""

import pandas as pd
import os

def load_historian_data(filepath):
    """
    Load historian CSV data.
    Args:
        filepath (str): Path to CSV
    Returns:
        pd.DataFrame: Dataframe with datetime index
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
        
    df = pd.read_csv(filepath)
    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.set_index('Timestamp')
    return df

def load_metadata(filepath):
    """
    Load vibration metadata.
    """
    return pd.read_csv(filepath)

def load_raw_vibration(vib_dir, filename):
    """
    Load a specific raw vibration file.
    """
    fpath = os.path.join(vib_dir, filename)
    if not os.path.exists(fpath):
        return None
    return pd.read_csv(fpath)
