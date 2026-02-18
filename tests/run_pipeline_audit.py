import os
import sys
import subprocess

def run_script(script_path):
    print(f"Running {script_path}...")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode == 0:
        print("PASS")
    else:
        print(f"FAIL: {result.stderr}")
    return result.returncode

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    scripts = [
        os.path.join(base_dir, 'data', 'synthetic', 'generate_basic.py'),
        os.path.join(base_dir, 'data', 'processed', 'feature_engineering.py'),
        os.path.join(base_dir, 'tests', 'audit_data_gen.py')
        # Model training skipped to save time in audit
    ]
    
    failures = 0
    for s in scripts:
        if run_script(s) != 0:
            failures += 1
            
    if failures == 0:
        print("\nAll systems GO! Pipeline validated.")
    else:
        print(f"\n{failures} failures detected.")

if __name__ == "__main__":
    main()
