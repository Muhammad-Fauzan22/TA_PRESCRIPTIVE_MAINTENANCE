@echo off
echo ===================================================
echo   TA_PRESCRIPTIVE_MAINTENANCE - Quick Start
echo ===================================================

echo [1/4] Installing requirements...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Failed to install requirements. Please check your internet connection or python environment.
    pause
    exit /b
)

echo [2/4] Generating Data...
python data/synthetic/generate_basic.py
if %errorlevel% neq 0 (
    echo Data generation failed.
    pause
    exit /b
)

echo [3/4] Running Feature Engineering...
python data/processed/feature_engineering.py
if %errorlevel% neq 0 (
    echo Feature engineering failed.
    pause
    exit /b
)

echo [4/4] Launching Dashboard...
echo Only need to do this once. If model is not trained, run: python models/lstm_model.py
streamlit run dashboard/app.py
pause
