"""Streamlit interface for Hospital Medicine Intelligence."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import logic

BASE_DIR = Path(__file__).resolve().parent
PAGES = ["Overview", "AI Demand Forecast", "Stockout Risk", "Reorder Recommendations",
         "Redistribution", "Reports", "Emergency Command Center", "Expiry Rescue Mission",
         "Demand Spike Detector", "HMI AI Assistant", "Crisis Simulator"]

st.set_page_config(page_title="Hospital Medicine Intelligence", page_icon="🏥", layout="wide")


@st.cache_data
def load_csv(name):
    return pd.read_csv(BASE_DIR / name)


@st.cache_data
def load_forecast():
    # Trusted file from this repository. Never load user-uploaded pickle files.
    bundle = joblib.load(BASE_DIR / "medicine_demand_model.pkl")
    return logic.forecast(bundle["model"], bundle["histories"], pd.Timestamp(bundle["last_date"]))


def table(df, empty="No records to show."):
    if df.empty:
        st.info(empty)
    else:
        st.dataframe(df, hide_index=True)


def metrics(values):
    for column, (label, value) in zip(st.columns(len(values)), values.items()):
        column.metric(label, value)


inventory = load_csv("inventory.csv")
st.sidebar.title("🏥 HMI Dashboard")
page = st.sidebar.radio("Navigation", PAGES)
hospital = st.sidebar.selectbox(
    "Choose a hospital", ["All Hospitals", *sorted(inventory["Hospital"].unique())],
    help="Filters inventory pages. Network-wide pages always include every hospital.")

try:
    predictions = load_forecast()
except Exception:
    st.error("Forecast unavailable, so recorded daily usage is shown. Run train_model.py to rebuild it.")
    predictions = pd.DataFrame(columns=["Date", "Hospital", "Medicine", "Predicted_Demand"])

network = logic.stock_risk(inventory, predictions)
local = network if hospital == "All Hospitals" else network[network["Hospital"] == hospital]
local_forecast = (predictions if hospital == "All Hospitals"
                  else predictions[predictions["Hospital"] == hospital])
COLUMNS = ["Hospital", "Medicine", "Stock", "Predicted_Demand", "Demand_Source", "Projected_Stock"]

st.title("Hospital Medicine Intelligence")
st.header(page)

if page == "Overview":
    counts = local["Status"].value_counts()
    metrics({"Inventory records": len(local), "Critical": int(counts.get("CRITICAL", 0)),
             "Warning": int(counts.get("WARNING", 0)),
             "Expiring in 30 days": int((local["Expiry_Days"] <= 30).sum())})
    table(local[["Hospital", "Medicine", "Stock", "Days_Left", "Expiry_Days", "Status"]])
    st.subheader("Stock status")
    st.bar_chart(counts)
    st.write("Chart summary: " + ", ".join(f"{n} {s.lower()}" for s, n in counts.items()) + ".")

elif page == "AI Demand Forecast":
    table(local_forecast, "No forecast available.")
    if not local_forecast.empty:
        total = local_forecast["Predicted_Demand"].sum()
        st.line_chart(local_forecast.pivot_table(
            index="Date", columns="Medicine", values="Predicted_Demand", aggfunc="sum"))
        st.write(f"Chart summary: {total:.0f} units predicted over the next 7 days.")

elif page == "Stockout Risk":
    count = int((local["Stockout_Status"] == "HIGH RISK").sum())
    st.write(f"{count} medicine records are at high risk of running out within 7 days.")
    table(local[[*COLUMNS, "Stockout_Status"]])

elif page == "Reorder Recommendations":
    table(local[local["Suggested_Order"] > 0][[*COLUMNS, "Suggested_Order"]], "No reorder needed.")
    st.caption("Uses an illustrative 7-day safety buffer. Human review is required.")

elif page in ("Redistribution", "Expiry Rescue Mission"):
    rescue = page == "Expiry Rescue Mission"
    if rescue:
        st.subheader("Medicines approaching expiry")
        table(inventory[inventory["Expiry_Days"].between(1, 30)], "Nothing expires within 30 days.")
    st.subheader("Suggested transfers")
    table(logic.transfers(inventory, expiring_only=rescue), "No suitable transfers found.")
    st.caption("Check batch, expiry, storage conditions and approvals before any transfer.")

elif page == "Reports":
    report = local[[*COLUMNS, "Stockout_Status", "Suggested_Order"]]
    st.download_button("Download risk report (CSV)", report.to_csv(index=False),
                       "hospital_medicine_risk_report.csv", "text/csv")
    table(report)

elif page == "Emergency Command Center":
    alerts = network[network["Status"] != "SAFE"].sort_values("Days_Left")
    metrics({"Hospitals monitored": network["Hospital"].nunique(),
             "Critical alerts": int((network["Status"] == "CRITICAL").sum()),
             "Warning alerts": int((network["Status"] == "WARNING").sum())})
    table(alerts[[*COLUMNS, "Days_Left", "Status"]], "All records are safe.")

elif page == "Demand Spike Detector":
    threshold = st.slider("Demand increase threshold (%)", 10, 200, 30, 10,
                          help="Flags increases at or above this percentage.")
    result = logic.spikes(load_csv("demand_history.csv"), threshold)
    found = int((result.get("Status") == "SPIKE").sum()) if not result.empty else 0
    st.write(f"{found} demand spikes detected.")
    table(result, "Not enough history.")

elif page == "HMI AI Assistant":
    with st.form("assistant"):
        question = st.text_input("Ask about critical, expiring or total stock", max_chars=200,
                                 placeholder="Which medicines are critical?").lower()
        asked = st.form_submit_button("Ask assistant")
    if asked:
        if "critical" in question or "stockout" in question:
            table(network[network["Status"] == "CRITICAL"][[*COLUMNS, "Status"]], "Nothing critical.")
        elif "expir" in question:
            table(inventory[inventory["Expiry_Days"].between(1, 30)], "Nothing near expiry.")
        elif "stock" in question or "total" in question or "hospital" in question:
            table(inventory.groupby("Hospital", as_index=False)["Stock"].sum())
        else:
            st.info("Try asking about critical medicines, expiry or total stock.")

elif page == "Crisis Simulator":
    increase = st.slider("Demand increase (%)", 0, 200, 50, 10, help="Extra demand during the crisis.")
    delay = st.slider("Supplier delay (days)", 0, 30, 5, help="Days added to the one-week window.")
    scenario = logic.crisis(local, increase, delay)
    metrics({"Critical": int((scenario["Crisis_Status"] == "CRITICAL").sum()),
             "Extra units needed": int(scenario["Extra_Stock_Needed"].sum())})
    table(scenario[["Hospital", "Medicine", "Stock", "Remaining_Stock", "Crisis_Status",
                    "Extra_Stock_Needed"]])

st.divider()
st.caption("Hackathon prototype using synthetic data. Not for clinical decisions.")
