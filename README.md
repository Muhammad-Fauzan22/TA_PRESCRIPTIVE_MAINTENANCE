# TA_PRESCRIPTIVE_MAINTENANCE

Developmemt of Prescriptive Maintenance System for Centrifugal Pump P-9011B.

## Structure
- `dashboard/`: Streamlit Application
- `data/`: Data storage (Raw, Synthetic, Processed)
- `docs/`: Documentation & FMEA
- `models/`: LSTM Model & Training Scripts
- `tests/`: Validation Scripts
- `utils/`: Helper functions

## Installation
1. Create environment: `python -m venv venv`
2. Activate: `venv/Scripts/activate`
3. Install reqs: `pip install -r requirements.txt`

## Usage
1. **Generate Data**:
   ```bash
   python data/synthetic/generate_basic.py
   python data/processed/feature_engineering.py
   ```

2. **Train Model** (Optional, weights included):
   ```bash
   python models/lstm_model.py
   ```

3. **Run Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

## Author
Fauzan (ITS Surabaya)
