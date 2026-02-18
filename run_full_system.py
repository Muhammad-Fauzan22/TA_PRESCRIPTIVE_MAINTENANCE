import os
import sys
import subprocess
import time

def run_step(step_name, command, cwd):
    print(f"\n🚀 [STEP] {step_name}...")
    try:
        # Use sys.executable to ensure we use the active Python environment
        full_command = [sys.executable] + command.split()
        if command.startswith("streamlit"):
             full_command = [sys.executable, "-m", "streamlit"] + command.split()[1:]
        
        print(f"   ▶️ Executing: {' '.join(full_command)}")
        subprocess.run(full_command, check=True, cwd=cwd)
        print(f"   ✅ {step_name} Completed Successfully.")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ {step_name} Failed with error code {e.returncode}.")
        sys.exit(1)
    except Exception as e:
        print(f"   ❌ {step_name} Failed: {e}")
        sys.exit(1)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"📂 Working Directory: {base_dir}")
    
    # 1. Generate Data
    run_step("Data Generation", "data/synthetic/generate_basic.py", base_dir)
    
    # 2. Feature Engineering
    run_step("Feature Engineering", "data/processed/feature_engineering.py", base_dir)
    
    # 3. Model Training (Check if exists first, or just run it to be safe/fresh)
    # running lstm_model.py which trains and saves weights
    run_step("Model Training", "models/lstm_model.py", base_dir)
    
    # 4. Dashboard
    print("\n🌟 All systems go! Launching Dashboard...")
    time.sleep(2)
    run_step("Dashboard", "run_dashboard.py", base_dir)

if __name__ == "__main__":
    main()
