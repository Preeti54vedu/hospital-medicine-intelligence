# Hospital Medicine Intelligence

Prototype that helps hospitals spot medicine shortages and expiry risk early.

## Features
Stock status, 7-day demand forecast (Random Forest), stockout and reorder advice,
transfers between hospitals, expiry rescue, spike detection, crisis simulation, CSV report.

## Run
    pip install -r requirements.txt
    streamlit run app.py/first/dashboard.py

## Test
    pip install -r requirements-dev.txt
    python -m pytest

## Structure
- `app.py/first/logic.py`: inventory rules
- `app.py/first/dashboard.py`: interface

## Limitations
Data is synthetic. Medicines without demand history use recorded daily usage.
The assistant matches keywords and is not a language model.
