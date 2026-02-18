import pandas as pd
import os
import sys

def audit():
    print("Auditing Data Generation...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hist_file = os.path.join(base_dir, 'data', 'synthetic', 'PI_Historian_P9011B_2024_Raw_Perfect.csv')
    
    if os.path.exists(hist_file):
        df = pd.read_csv(hist_file)
        print(f"Historian Rows: {len(df)}")
        if len(df) > 35000:
            print("PASS: Data length correct.")
        else:
            print("FAIL: Data length insufficient.")
            
        if df['241-FIT-9011.PV'].isnull().sum() == 0:
             print("PASS: No missing values (or handled).")
    else:
        print("FAIL: Historian file missing.")

if __name__ == "__main__":
    audit()
