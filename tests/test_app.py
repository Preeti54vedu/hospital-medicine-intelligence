import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py" / "first"
sys.path.insert(0, str(APP))
import logic  # noqa: E402


def stock(*rows):
    return pd.DataFrame(rows, columns=["Hospital", "Medicine", "Stock", "Daily_Usage", "Expiry_Days"])


NO_FORECAST = pd.DataFrame(columns=["Hospital", "Medicine", "Predicted_Demand"])


def test_status_levels():
    df = stock(("A", "x", 10, 5, 90), ("A", "y", 50, 5, 90), ("A", "z", 500, 5, 90))
    assert list(logic.add_status(df)["Status"]) == ["CRITICAL", "WARNING", "SAFE"]


def test_missing_forecast_uses_recorded_usage():
    row = logic.stock_risk(stock(("A", "x", 20, 5, 90)), NO_FORECAST).iloc[0]
    assert row["Predicted_Demand"] == 35
    assert row["Stockout_Status"] == "HIGH RISK"


def test_donor_stock_is_not_promised_twice():
    df = stock(("A", "x", 80, 5, 90), ("B", "x", 0, 5, 90), ("C", "x", 0, 5, 90))
    assert logic.transfers(df)["Units"].sum() == 30


def test_expired_stock_is_never_transferred():
    df = stock(("A", "x", 500, 5, 0), ("B", "x", 0, 5, 90))
    assert logic.transfers(df).empty


PAGES = ["Overview", "AI Demand Forecast", "Stockout Risk", "Reorder Recommendations",
         "Redistribution", "Reports", "Emergency Command Center", "Expiry Rescue Mission",
         "Demand Spike Detector", "HMI AI Assistant", "Crisis Simulator"]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads(page):
    app = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error
