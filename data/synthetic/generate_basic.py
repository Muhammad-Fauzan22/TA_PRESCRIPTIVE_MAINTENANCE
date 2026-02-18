import pandas as pd
import numpy as np
import os

# Config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_SYNTHETIC_DIR = os.path.join(BASE_DIR, 'data', 'synthetic')
RAW_VIB_DIR = os.path.join(DATA_SYNTHETIC_DIR, 'raw_vibration')
HISTORIAN_FILE = os.path.join(DATA_SYNTHETIC_DIR, 'PI_Historian_P9011B_2024_Raw_Perfect.csv')
METADATA_FILE = os.path.join(RAW_VIB_DIR, 'metadata_vibration.csv')

os.makedirs(RAW_VIB_DIR, exist_ok=True)

def main():
    print("Generating Basic Data...")
    dates = pd.date_range('2024-01-01', '2024-12-31 23:45:00', freq='15min')
    n = len(dates)
    
    # Random walk for process params
    flow = np.cumsum(np.random.normal(0, 0.1, n))
    flow = 160 + (flow - flow.mean()) / flow.std() * 10
    flow = np.clip(flow, 100, 200)
    
    # Correlated params
    press_suc = 3.5 + np.random.normal(0, 0.05, n)
    press_dis = press_suc + (flow/160)*10 + np.random.normal(0, 0.1, n)
    
    vib = 1.5 + np.random.normal(0, 0.1, n)
    
    # Fault Injection
    # 1. Bearing Fault (March)
    mask1 = (dates.month == 3) & (dates.day > 10) & (dates.day < 20)
    vib[mask1] += 3.0 + np.random.normal(0, 0.5, sum(mask1))
    
    # 2. Seal Leak (June)
    mask2 = (dates.month == 6) & (dates.day > 5) & (dates.day < 15)
    press_dis[mask2] -= 2.0
    
    # 3. Cavitation (Sept)
    mask3 = (dates.month == 9) & (dates.day > 1) & (dates.day < 10)
    vib[mask3] += 5.0 * np.random.rand(sum(mask3))
    flow[mask3] *= 0.8
    
    df = pd.DataFrame({
        'Timestamp': dates,
        '241-FIT-9011.PV': flow,
        '241-PIT-9011A.PV': press_suc,
        '241-PIT-9011B.PV': press_dis,
        '241-TIT-9011.PV': 45 + np.random.normal(0, 1, n),
        '241-TIT-9011A.PV': 60 + np.random.normal(0, 2, n),
        '241-VIT-9011.PV': vib,
        '241-II-9011.PV': 50 + (flow/160)*10,
        '241-FCV-9011.OP': 60 + np.random.normal(0, 1, n),
        '241-SE-9011.PV': 2950 + np.random.normal(0, 5, n),
        '241-LT-9011.PV': 50 + np.random.normal(0, 2, n),
        'Fault_Label': 0
    })
    
    df.loc[mask1, 'Fault_Label'] = 1
    df.loc[mask2, 'Fault_Label'] = 2
    df.loc[mask3, 'Fault_Label'] = 3
    
    df.to_csv(HISTORIAN_FILE, index=False)
    print(f"Saved {HISTORIAN_FILE}")
    
    # Raw Files
    meta = []
    for i in range(3):
        ts = dates[0] + pd.Timedelta(days=i*100) # Just dummy timestamps
        fname = f"VIB_RAW_{ts.strftime('%Y%m%d_%H%M%S')}.csv"
        # Create dummy wave
        t = np.linspace(0, 1, 1024)
        amp = np.sin(2*np.pi*50*t) + np.random.normal(0, 0.1, 1024)
        pd.DataFrame({'time': t, 'amp': amp}).to_csv(os.path.join(RAW_VIB_DIR, fname), index=False)
        meta.append({'timestamp': ts, 'filename': fname, 'rpm': 2950, 'fault_mode': 0})
        
    pd.DataFrame(meta).to_csv(METADATA_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
