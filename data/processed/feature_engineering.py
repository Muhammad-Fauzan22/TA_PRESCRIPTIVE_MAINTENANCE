"""
feature_engineering.py

Process raw historian data into features for the LSTM model.
Calculates physics-based indicators.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler

# Add utils to path
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)), 'utils')
sys.path.append(utils_dir)

import physics_calculations as phys

# Config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_FILE = os.path.join(DATA_DIR, 'synthetic', 'PI_Historian_P9011B_2024_Raw_Perfect.csv')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
OUTPUT_FILE = os.path.join(PROCESSED_DIR, 'data_with_features.csv')
SCALER_FILE = os.path.join(BASE_DIR, 'models', 'model_weights', 'scaler.pkl')

def perform_feature_engineering():
    print("Starting Feature Engineering...")
    
    if not os.path.exists(RAW_FILE):
        print(f"Error: Raw file not found at {RAW_FILE}")
        return

    df = pd.read_csv(RAW_FILE)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.set_index('Timestamp')
    
    # Calculate Physics Features
    # 1. Head
    df['Calc_Head'] = phys.calculate_head(
        df['241-PIT-9011A.PV'], 
        df['241-PIT-9011B.PV']
    )
    
    # 2. Hydraulic Power
    # Flow is m3/h
    df['Calc_Hydraulic_Power'] = df.apply(
        lambda row: phys.calculate_hydraulic_power(row['241-FIT-9011.PV'], row['Calc_Head']), axis=1
    )
    
    # 3. Efficiency
    # Motor Power approx = Amps * Volts * 1.732 * PF / 1000
    # Shaft Power = Motor Power * Motor Eff
    # Pump Eff = Hyd Power / Shaft Power
    
    # We can use the util function, but for vectorization let's do it here or apply
    df['Calc_Efficiency'] = df.apply(
        lambda row: phys.calculate_efficiency(
            row['241-FIT-9011.PV'], 
            row['Calc_Head'],
            current_a=row['241-II-9011.PV']
        ), axis=1
    )
    
    # 4. NPSH Available (Estimation)
    # Vapor pressure of Amine at 45C approx 0.1 bar (simplified)
    # P_vapor varies with temp. Log approximation: P_vap = exp(A - B/(T+C))
    # For now, use constant 0.05 bar as per generic requirement or simple function of Temp
    # T is in 241-TIT-9011.PV
    
    # Simple Antoine-like for water-like substance shifted ?
    # Let's use 0.05 bar base + small temp factor
    p_vapor = 0.05 + (df['241-TIT-9011.PV'] - 30.0) * 0.002
    df['Calc_NPSHa'] = df.apply(
        lambda row: phys.calculate_npsha(
            row['241-PIT-9011A.PV'], 
            0.05, # Simplification
            row['241-TIT-9011.PV']
        ), axis=1
    )
    
    # 5. NPSH Required (Curve)
    # NPSHr = 2.5 + 0.01 * Q (dummy curve)
    # Better: 2.0 + (Q/Rated_Q)^2 * 1.5
    q_ratio = df['241-FIT-9011.PV'] / 160.0
    df['Calc_NPSHr'] = 2.0 + (q_ratio**2) * 1.5
    
    # 6. NPSH Margin
    df['Calc_NPSH_Margin'] = df['Calc_NPSHa'] - df['Calc_NPSHr']
    
    # Clean up any infinites
    df = df.replace([np.inf, -np.inf], np.nan).fillna(method='ffill').fillna(0)
    
    # Save processed data
    df.to_csv(OUTPUT_FILE)
    print(f"Features saved to {OUTPUT_FILE}")
    
    # Scaling
    feature_cols = [
        '241-FIT-9011.PV', '241-PIT-9011A.PV', '241-PIT-9011B.PV', 
        '241-TIT-9011.PV', '241-TIT-9011A.PV', '241-VIT-9011.PV', 
        '241-II-9011.PV', '241-SE-9011.PV', 'Calc_Head', 
        'Calc_Efficiency', 'Calc_NPSH_Margin'
    ]
    
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    joblib.dump(scaler, SCALER_FILE)
    print(f"Scaler saved to {SCALER_FILE}")
    print("Feature Engineering Complete.")

if __name__ == "__main__":
    perform_feature_engineering()
