# -*- coding: utf-8 -*-
"""
generate_synthetic_data.py

Enhanced data generation script for Prescriptive Maintenance Thesis.
Generates:
1. Historian Data (15-min intervals, 1 year)
2. Raw Vibration Data (High frequency, specific intervals)
3. Metadata for vibration files

Author: Swarm AI - Software Developer
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import scipy.signal as signal
from scipy.fft import fft, fftfreq
import random

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_SYNTHETIC_DIR = os.path.join(BASE_DIR, 'data', 'synthetic')
RAW_VIB_DIR = os.path.join(DATA_SYNTHETIC_DIR, 'raw_vibration')
HISTORIAN_FILE = os.path.join(DATA_SYNTHETIC_DIR, 'PI_Historian_P9011B_2024_Raw_Perfect.csv')
METADATA_FILE = os.path.join(RAW_VIB_DIR, 'metadata_vibration.csv')

# Ensure directories exist
os.makedirs(RAW_VIB_DIR, exist_ok=True)

# --- PHYSICS CONSTANTS ---
MAX_FLOW = 250.0               
SHUTOFF_HEAD_M = 145.0          
RATED_FLOW = 160.0               
RATED_HEAD = 132.0 
B_HEAD = (SHUTOFF_HEAD_M - RATED_HEAD) / (RATED_FLOW**2)   
SG_AMINE = 0.85                 
VOLTAGE = 380.0                 
PF = 0.85                       
EFF_MOTOR = 0.92                
EFF_PUMP_BEP = 0.78             
RATED_RPM = 2950.0               

# --- VIBRATION CONSTANTS ---
FS = 25600                       
DURATION_VIB = 2.0                
N_VIB_SAMPLES = int(FS * DURATION_VIB)
VIB_TIME = np.linspace(0, DURATION_VIB, N_VIB_SAMPLES, endpoint=False)

# Bearing Frequencies (approx 6205)
FREQ_RPM = RATED_RPM / 60.0        
BPFO = 3.57 * FREQ_RPM            
BPFI = 5.43 * FREQ_RPM            
BSF = 2.36 * FREQ_RPM             
FTF = 0.398 * FREQ_RPM            

def log_message(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

def get_fault_schedule():
    """Defined fault schedule as per requirements."""
    # (Mode, Pre-failure Days, Failure Date, Name)
    # Mode: 1=Bearing, 2=Seal, 3=Cavitation
    return [
        (1, 14, pd.Timestamp('2024-03-15'), 'Bearing Fault'),
        (2, 7, pd.Timestamp('2024-06-10'), 'Seal Leak'),
        (3, 5, pd.Timestamp('2024-09-05'), 'Cavitation')
    ]

def generate_historian():
    log_message("Generating 1-year historian data (15-min intervals)...")
    dates = pd.date_range('2024-01-01', '2024-12-31 23:45:00', freq='15min')
    n = len(dates)
    
    # 1. Operational Parameters
    day_of_year = dates.dayofyear
    hour_of_day = dates.hour
    
    # Ambient Temp pattern
    t_amb = 30 + 5 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 1.0, n)
    
    # Flow Setpoint pattern
    sp_season = 20 * np.sin(2 * np.pi * (day_of_year - 150) / 365)
    sp_daily = 5 * np.sin(2 * np.pi * (hour_of_day - 12) / 24)
    sp_rw = np.cumsum(np.random.normal(0, 0.2, n)) # Random walk
    sp_rw = (sp_rw - sp_rw.mean()) / sp_rw.std() * 2 # Normalize
    
    sp_flow = 140 + sp_season + sp_daily + sp_rw
    sp_flow = np.clip(sp_flow, 120, 200) # Keep within realistic bounds
    
    # Valve Opening (approx linear with flow)
    valve_op = (sp_flow / MAX_FLOW) * 100 + np.random.normal(0, 1.0, n)
    valve_op = np.clip(valve_op, 0, 100)
    
    # Actual Flow (lagged response)
    raw_target = (valve_op / 100.0) * MAX_FLOW
    actual_flow = np.zeros(n)
    actual_flow[0] = raw_target[0]
    for i in range(1, n):
        # First order lag
        actual_flow[i] = 0.9 * actual_flow[i-1] + 0.1 * raw_target[i] + np.random.normal(0, 0.5)
    actual_flow = np.maximum(0, actual_flow)
    
    rpm = RATED_RPM + np.random.normal(0, 2.0, n)
    
    # 2. Fault Injection
    orders = get_fault_schedule()
    status = np.ones(n) # 1=Run, 0=Stop
    
    # Fault factors
    vib_adder = np.zeros(n)
    temp_adder = np.zeros(n)
    level_mult = np.ones(n)
    head_factor = np.ones(n)
    ramp_seal = np.zeros(n)
    ramp_hyd = np.zeros(n)
    
    # Use simple integer indexing since our arrays are aligned with dates
    df_dates = pd.DataFrame({'Timestamp': dates})
    timestamp_values = dates.values # Numpy array of datetimes
    
    for mode, pre, fail_dt, name in orders:
        start_dt = fail_dt - pd.Timedelta(days=pre) # Timestamp
        # Convert to numpy datetime64
        start_ts = np.datetime64(start_dt)
        fail_ts = np.datetime64(fail_dt)
        
        # Boolean mask on numpy array
        mask_fault = (timestamp_values >= start_ts) & (timestamp_values <= fail_ts)
        
        if not np.any(mask_fault): continue
        
        # Get integer indices using np.where
        idx_fault = np.where(mask_fault)[0]
        ramp = np.linspace(0, 1, len(idx_fault))
        
        if mode == 1: # Bearing
            # Vibration spikes
            spikes = np.random.choice([0,1], len(idx_fault), p=[0.95,0.05]) * ramp * np.random.uniform(2,8)
            vib_adder[idx_fault] += ramp * 6.0 + spikes
            temp_adder[idx_fault] += ramp * 25.0
            
        elif mode == 2: # Seal
            level_mult[idx_fault] = 1.0 - ramp * 0.2
            ramp_seal[idx_fault] = np.maximum(ramp_seal[idx_fault], ramp)
            
        elif mode == 3: # Cavitation
            head_factor[idx_fault] = 1.0 - ramp * 0.25
            ramp_hyd[idx_fault] = np.maximum(ramp_hyd[idx_fault], ramp)
            
        # Downtime after failure
        dt_days = np.random.randint(2, 5)
        dt_end = fail_dt + pd.Timedelta(days=dt_days)
        end_ts = np.datetime64(dt_end)
        
        mask_down = (timestamp_values > fail_ts) & (timestamp_values <= end_ts)
        idx_down = np.where(mask_down)[0]
        status[idx_down] = 0

        
    # 3. Physics Calculations
    
    # Level simulation (Suction tank)
    level = np.zeros(n)
    curr_level = 50.0
    for i in range(n):
        is_run = (actual_flow[i] > 10.0) and (status[i] == 1)
        # Random inflow/outflow balance
        delta = np.random.normal(0, 0.2)
        if is_run: 
            delta -= 0.05 * level_mult[i] # Net drain when running
        else:
            delta += 0.05 # Refill when stopped
            
        curr_level += delta
        curr_level = np.clip(curr_level, 20, 90) # Control loops keeps it in range
        level[i] = curr_level
        
    # Pressures
    head_curve = (SHUTOFF_HEAD_M - B_HEAD * (actual_flow**2)) 
    head = head_curve * head_factor
    head += np.random.normal(0, 0.2, n)
    head = np.maximum(0, head)
    
    p_suc = 3.5 + (level/100)*0.5 + np.random.normal(0, 0.05, n) # ~3.5-4.0 bar
    p_dis = p_suc + (head * SG_AMINE / 10.2) + np.random.normal(0, 0.1, n)
    
    # Seal leak affects pressure stability
    p_dis += np.random.normal(0, 0.5, n) * ramp_seal
    
    # Power
    ph_kw = (actual_flow * head * SG_AMINE) / 367.0
    # Motor amps approximation
    amps = (ph_kw * 1000) / (EFF_PUMP_BEP * 1.732 * VOLTAGE * PF * EFF_MOTOR)
    amps += np.random.normal(0, 1.0, n)
    
    # Temperatures
    t_fluid = t_amb + 5 + (actual_flow/RATED_FLOW)*5 + np.random.normal(0, 0.2, n)
    t_bear = t_amb + 20 + (actual_flow/RATED_FLOW)*10 + np.random.normal(0, 0.5, n) + temp_adder
    
    # Vibration (Overall RMS)
    base_vib = 1.0 + (actual_flow/RATED_FLOW)*0.5 + np.random.normal(0, 0.1, n) # Normal ~1.5 mm/s
    vib = base_vib + vib_adder
    # Cavitation adds chaotic vibration
    vib = vib * (1 + ramp_seal*0.2) * (1 + ramp_hyd*3.0) 
    
    # Apply shutdown state
    down = (status == 0)
    actual_flow[down] = 0
    amps[down] = 0
    valve_op[down] = 0
    rpm[down] = 0
    p_suc[down] = 4.0 # Equalize
    p_dis[down] = 4.0
    vib[down] = 0.05 + np.random.normal(0, 0.01, down.sum())
    
    # Thermal decay during shutdown
    for i in range(1, n):
        if down[i]:
            t_fluid[i] = t_fluid[i-1]*0.95 + t_amb[i]*0.05
            t_bear[i] = t_bear[i-1]*0.95 + t_amb[i]*0.05

    # DataFrame construction
    df = pd.DataFrame({
        'Timestamp': dates,
        '241-FIT-9011.PV': np.round(actual_flow, 2), # Flow m3/h
        '241-PIT-9011A.PV': np.round(p_suc, 2),      # Suction Pres bar
        '241-PIT-9011B.PV': np.round(p_dis, 2),      # Discharge Pres bar
        '241-TIT-9011.PV': np.round(t_fluid, 2),     # Fluid Temp degC
        '241-TIT-9011A.PV': np.round(t_bear, 2),     # Bearing Temp degC
        '241-VIT-9011.PV': np.round(vib, 3),         # Vib Velocity mm/s
        '241-II-9011.PV': np.round(amps, 2),         # Motor Current A
        '241-FCV-9011.OP': np.round(valve_op, 2),    # Valve Pos %
        '241-SE-9011.PV': np.round(rpm, 1),          # Speed RPM
        '241-LT-9011.PV': np.round(level, 2)         # Level %
    })
    
    # Inject imperfections
    n_nan = int(n * 0.001)
    nan_idx = np.random.choice(n, n_nan, replace=False)
    df.loc[nan_idx, '241-VIT-9011.PV'] = np.nan # Missing values
    
    # Identify fault labels for ground truth (optional / for testing)
    df['Fault_Label'] = 0
    for mode, pre, fail_dt, name in orders:
        start_dt = fail_dt - pd.Timedelta(days=pre)
        mask = (df['Timestamp'] >= start_dt) & (df['Timestamp'] <= fail_dt)
        df.loc[mask, 'Fault_Label'] = mode
        
    return df

def generate_vib_waveform(fault_mode, rpm_val, severity=0.0):
    """Generates 2-second vibration waveform based on fault type."""
    t = VIB_TIME
    freq_rot = rpm_val / 60.0
    
    # Base noise
    sig = np.random.normal(0, 0.05, N_VIB_SAMPLES)
    
    # 1X, 2X, 3X Harmonics (Unbalance/Misalignment which is always present to some degree)
    sig += 0.1 * np.sin(2 * np.pi * 1 * freq_rot * t + np.random.uniform(0, 2*np.pi))
    sig += 0.05 * np.sin(2 * np.pi * 2 * freq_rot * t + np.random.uniform(0, 2*np.pi))
    
    if fault_mode == 1: # Bearing Fault
        # Impact modulation
        # High freq carrier modulated by BPFO/BPFI
        carrier = np.sin(2 * np.pi * 3000 * t) # Ringing
        modulator = 0.5 * (1 + np.sin(2 * np.pi * BPFO * t))
        
        # Impacts
        n_imp = int(BPFO * DURATION_VIB)
        indices = np.linspace(0, N_VIB_SAMPLES-100, n_imp).astype(int)
        
        impact_sig = np.zeros_like(sig)
        imp_kernel = signal.unit_impulse(100) * np.exp(-np.linspace(0, 5, 100))
        
        for idx in indices:
            # Jitter
            idx += np.random.randint(-50, 50)
            if idx > 0 and idx < N_VIB_SAMPLES - 100:
                impact_sig[idx:idx+100] += imp_kernel * (1 + severity)
                
        sig += impact_sig * 2.0
    
    elif fault_mode == 3: # Cavitation
        # Random wideband noise + bubbling
        cav_noise = np.random.normal(0, 0.2 + severity, N_VIB_SAMPLES)
        # Amplitude modulation at low freq (flow turbulence)
        am = 1 + 0.3 * np.sin(2 * np.pi * 10 * t) 
        sig += cav_noise * am
        
    elif fault_mode == 2: # Seal
        # Mostly white noise increase
        sig += np.random.normal(0, 0.1 + severity*0.5, N_VIB_SAMPLES)

    return sig

def generate_raw_files(df):
    log_message("Generating Raw Vibration Files...")
    meta_data = []
    
    # Strategy: 
    # 1. Normal operation: 1 file every day at 12:00
    # 2. Fault period: 1 file every 6 hours
    
    timestamps_to_gen = []
    
    # Normal days
    mask_normal = (df['Fault_Label'] == 0) & (df['Timestamp'].dt.hour == 12) & (df['Timestamp'].dt.minute == 0)
    timestamps_to_gen.extend(df.loc[mask_normal, 'Timestamp'].tolist())
    
    # Fault days
    mask_fault = (df['Fault_Label'] != 0) & (df['Timestamp'].dt.hour % 6 == 0) & (df['Timestamp'].dt.minute == 0)
    timestamps_to_gen.extend(df.loc[mask_fault, 'Timestamp'].tolist())
    
    timestamps_to_gen = sorted(list(set(timestamps_to_gen)))
    log_message(f"Total raw files to generate: {len(timestamps_to_gen)}")
    
    for i, ts in enumerate(timestamps_to_gen):
        if i % 50 == 0: log_message(f"Processing {i}/{len(timestamps_to_gen)}")
        
        row = df[df['Timestamp'] == ts].iloc[0]
        mode = int(row['Fault_Label'])
        rpm = row['241-SE-9011.PV']
        
        # Determine severity based on overall Vib level vs Baseline
        vib_val = row['241-VIT-9011.PV']
        if pd.isna(vib_val): vib_val = 1.0
        severity = max(0, vib_val - 1.5) # Baseline approx 1.5
        
        if rpm < 100: # Pump stopped
            sig = np.random.normal(0, 0.01, N_VIB_SAMPLES)
        else:
            sig = generate_vib_waveform(mode, rpm, severity)
            
            # Scale to match RMS of historian approximately
            curr_rms = np.sqrt(np.mean(sig**2))
            if curr_rms > 0:
                sig = sig * (vib_val / curr_rms)
        
        fname = f"VIB_RAW_{ts.strftime('%Y%m%d_%H%M%S')}.csv"
        fpath = os.path.join(RAW_VIB_DIR, fname)
        
        # Save raw file (time, amp)
        # Using float32 to save space
        np.savetxt(fpath, np.column_stack((VIB_TIME, sig)), delimiter=',', header='time_s,amplitude_g', comments='', fmt=['%.4f', '%.4f'])
        
        meta_data.append({
            'timestamp': ts,
            'filename': fname,
            'rpm': rpm,
            'fault_mode': mode,
            'vibration_rms_historian': vib_val
        })
        
    # Save Metadata
    pd.DataFrame(meta_data).to_csv(METADATA_FILE, index=False)
    log_message(f"Metadata saved to {METADATA_FILE}")

def main():
    log_message("Starting Data Generation Pipeline...")
    
    # 1. Generate Historian
    df_hist = generate_historian()
    
    # Save Full Historian
    df_hist.drop(columns=['Fault_Label']).to_csv(HISTORIAN_FILE, index=False)
    log_message(f"Historian data saved to {HISTORIAN_FILE}")
    
    # 2. Generate Raw Vibration
    generate_raw_files(df_hist)
    
    log_message("Data Generation Complete.")

if __name__ == "__main__":
    main()
