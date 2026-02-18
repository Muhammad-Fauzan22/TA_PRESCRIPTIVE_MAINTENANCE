import os
import sys
import subprocess
import webbrowser
import time

def main():
    """
    Robust launcher for the Streamlit dashboard.
    Handles path issues and ensures the correct environment is used.
    """
    print("🚀 Initializing Prescriptive Maintenance Dashboard...")
    
    # Get base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)
    print(f"📂 Working Directory: {base_dir}")
    
    # Check for dashboard file
    app_path = os.path.join(base_dir, "dashboard", "app.py")
    if not os.path.exists(app_path):
        print(f"❌ Error: Dashboard file not found at {app_path}")
        return

    # Construct command
    # Use sys.executable to ensure we use the same Python interpreter
    cmd = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py"]
    
    print(f"▶️  Executing: {' '.join(cmd)}")
    print("⏳ Starting Streamlit server... (Press Ctrl+C to stop)")
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped.")
    except Exception as e:
        print(f"\n❌ Failed to start dashboard: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
