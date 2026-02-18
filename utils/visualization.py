"""
visualization.py

Utility for plotting data using Plotly and Matplotlib.
"""

import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_time_series(df, columns, title="Time Series Plot"):
    """
    Create an interactive time series plot.
    """
    fig = go.Figure()
    for col in columns:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], mode='lines', name=col))
    
    fig.update_layout(title=title, xaxis_title="Timestamp", yaxis_title="Value", template="plotly_dark")
    return fig

def plot_fft(signal_data, fs, title="FFT Analysis"):
    """
    Plot FFT of a vibration signal.
    """
    n = len(signal_data)
    yf = np.abs(np.fft.fft(signal_data))[:n//2]
    xf = np.fft.fftfreq(n, 1/fs)[:n//2]
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(xf, yf)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, 2000) # Focus on low-mid freq
    ax.grid(True)
    return fig

def plot_gauge(value, title, min_val, max_val, thresholds=None):
    """
    Create a gauge chart.
    thresholds: list of [limit, color]
    """
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        gauge = {
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [min_val, max_val], 'color': "lightgray"}
            ]
        }
    ))
    return fig
