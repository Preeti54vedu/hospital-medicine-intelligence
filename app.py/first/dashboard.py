
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hospital Medicine Intelligence",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FC;
    color: #1E293B;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14243A;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9;
}
/* Fix text inside blue information boxes */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #EAF2FF;
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #1E3A5F !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] svg {
    color: #2563EB !important;
}
/* Sidebar navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background-color: transparent;
    border-radius: 8px;
    padding: 7px;
}

/* Main headings */
h1 {
    color: #14243A !important;
    font-weight: 750;
}

h2, h3 {
    color: #23476B !important;
    font-weight: 650;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF, #F8FBFF);
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #087E8B;
    box-shadow: 0 4px 15px rgba(20, 36, 58, 0.07);
    transition: all 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 22px rgba(20, 36, 58, 0.12);
}


/* Metric values */
[data-testid="stMetricValue"] {
    color: #087E8B;
    font-weight: 750;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #087E8B;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #066873;
    color: white;
    border: none;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

/* Input fields */
.stTextInput input,
.stSelectbox,
.stNumberInput input {
    border-radius: 9px;
}

/* Dividers */
hr {
    border-color: #DCE5EF;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏥 HMI Dashboard")
st.sidebar.write("Hospital Inventory Management")

st.sidebar.info(
    "Monitor medicine availability, expiry and stock risks."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "AI Demand Forecast",
        "Stockout Risk",
        "Reorder Recommendations",
        "Redistribution",
        "Reports",
        "Emergency Command Center",
        "Expiry Rescue Mission",
        "Demand Spike Detector",
        "HMI AI Assistant",
        "Crisis Simulator"
        
    ]
)

# ==========================================
# 4. MAIN TITLE
# ==========================================



st.markdown("""
<div style="background: linear-gradient(120deg, #14243A, #087E8B);
            padding: 32px; border-radius: 18px; margin-bottom: 25px;">

<p style="color: #A7DDE0; font-size: 14px; letter-spacing: 2px;">
HMI • HEALTHCARE INTELLIGENCE
</p>

<h1 style="color: white; font-size: 34px; margin: 0;">
Hospital Medicine Intelligence
</h1>

<p style="color: #E0F2F1; font-size: 16px;">
Intelligent inventory monitoring, demand forecasting
and medicine risk management.
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. LOAD INVENTORY DATA
# ==========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

inventory_all = pd.read_csv(BASE_DIR / "inventory.csv")

# Keep a separate copy for hospital filtering
data = inventory_all.copy()

st.sidebar.subheader("Hospital Filter")

hospitals = ["All Hospitals"] + sorted(
    data["Hospital"].dropna().unique()
)

selected_hospital = st.sidebar.selectbox(
    "Choose a hospital",
    hospitals
)

if selected_hospital != "All Hospitals":
    data = data[
        data["Hospital"] == selected_hospital
    ].copy()

# Calculate estimated stock days
data["Days_Left"] = (
    data["Stock"] /
    data["Daily_Usage"].replace(0, float("nan"))
)

# ==========================================
# 6. INVENTORY RISK CLASSIFICATION
# ==========================================

def explain_risk(row):

    if row["Days_Left"] <= 5:
        return "Very low stock"

    elif row["Expiry_Days"] <= 7:
        return "Expiring very soon"

    elif row["Days_Left"] <= 15:
        return "Low stock"

    elif row["Expiry_Days"] <= 30:
        return "Expiry approaching"

    else:
        return "Stock is sufficient"


data["Status"] = "SAFE"

data.loc[
    (data["Days_Left"] <= 15) |
    (data["Expiry_Days"] <= 30),
    "Status"
] = "WARNING"

data.loc[
    (data["Days_Left"] <= 5) |
    (data["Expiry_Days"] <= 7),
    "Status"
] = "CRITICAL"

data["Risk_Reason"] = data.apply(
    explain_risk,
    axis=1
)

# ==========================================
# 7. LOAD MULTI-HOSPITAL ML MODEL
# ==========================================

forecast_available = False


forecast_df = pd.DataFrame(
    columns=[
        "Date",
        "Hospital",
        "Medicine",
        "Predicted_Demand"
    ]
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

try:
    bundle = joblib.load(BASE_DIR / "medicine_demand_model.pkl")

    model = bundle["model"]
    last_date = pd.Timestamp(bundle["last_date"])
    histories = bundle["histories"]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=7
    )
    forecast_records = []

    for (hospital, medicine), history in histories.items():

        recent_values = history.copy()

        for forecast_date in future_dates:

            recent_average = sum(
                recent_values[-7:]
            ) / 7

            input_data = pd.DataFrame([{
                "Hospital": hospital,
                "Medicine": medicine,
                "Day": forecast_date.day,
                "Weekday": forecast_date.weekday(),
                "Recent_7_Day_Avg": recent_average
            }])

            prediction = float(
                model.predict(input_data)[0]
            )

            prediction = max(0, prediction)

            forecast_records.append({
                "Date": forecast_date.date(),
                "Hospital": hospital,
                "Medicine": medicine,
                "Predicted_Demand": round(prediction, 2)
            })

            recent_values.append(prediction)

    forecast_df = pd.DataFrame(forecast_records)

    forecast_available = True

except FileNotFoundError:

    st.warning(
        "ML model not found. Run python train_model.py first."
    )

except Exception as error:

    st.error(
        f"Could not load the ML forecast: {error}"
    )

# ==========================================
# 8. PREPARE STOCKOUT RISK DATA
# ==========================================

risk_data = pd.DataFrame()

if forecast_available:

    # Filter forecast for selected hospital
    selected_forecast = forecast_df.copy()

    if selected_hospital != "All Hospitals":

        selected_forecast = selected_forecast[
            selected_forecast["Hospital"] == selected_hospital
        ]

    # Calculate total 7-day demand
    demand_summary = selected_forecast.groupby(
        ["Hospital", "Medicine"]
    )["Predicted_Demand"].sum().reset_index()

    # Match demand with inventory
    risk_data = data.merge(
        demand_summary,
        on=["Hospital", "Medicine"],
        how="left"
    )

    risk_data["Predicted_Demand"] = (
        risk_data["Predicted_Demand"].fillna(0)
    )

    # Calculate projected stock
    risk_data["Projected_Stock"] = (
        risk_data["Stock"] -
        risk_data["Predicted_Demand"]
    )

    # Classify stockout risk
    def classify_stockout(row):

        if row["Projected_Stock"] <= 0:
            return "HIGH RISK"

        elif row["Days_Left"] <= 10:
            return "WARNING"

        else:
            return "SAFE"

    risk_data["Stockout_Status"] = risk_data.apply(
        classify_stockout,
        axis=1
    )

    # Calculate reorder recommendations
    risk_data["Recommended_Stock"] = (
        risk_data["Daily_Usage"] * 7
    )

    risk_data["Suggested_Order"] = (
        risk_data["Recommended_Stock"]
        - risk_data["Projected_Stock"]
    ).clip(lower=0).round().astype(int)

    risk_data["Reorder_Status"] = risk_data[
        "Suggested_Order"
    ].apply(
        lambda quantity:
        "REORDER SUGGESTED"
        if quantity > 0
        else "STOCK SUFFICIENT"
    )

# ==========================================
# 9. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.header("Hospital Overview")

    col1, col2, col3 = st.columns(3)

    critical_count = (
        data["Days_Left"] <= 5
    ).sum()

    expiry_count = (
        data["Expiry_Days"] <= 30
    ).sum()

    col1.metric(
        "Inventory Records",
        len(data)
    )

    col2.metric(
        "Critical Stock Alerts",
        int(critical_count)
    )

    col3.metric(
        "Expiring Within 30 Days",
        int(expiry_count)
    )

    st.subheader("Medicine Inventory")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Medicine Stock Analysis")

    status_counts = data["Status"].value_counts()

    col1, col2 = st.columns(2)

    with col1:

        st.write("Stock Status Distribution")

        st.bar_chart(status_counts)

    with col2:

        st.write("Status Breakdown")

        fig, ax = plt.subplots(figsize=(5, 5))

        status_counts.plot.pie(
            autopct="%1.1f%%",
            ax=ax
        )

        ax.set_ylabel("")

        st.pyplot(fig)

        plt.close(fig)

    st.subheader("Expiry Alerts")

    expiring = data[
        data["Expiry_Days"] <= 30
    ]

    st.dataframe(
        expiring,
        use_container_width=True
    )

# ==========================================
# 10. AI DEMAND FORECAST PAGE
# ==========================================

elif page == "AI Demand Forecast":

    st.header("🤖 AI Medicine Demand Forecast")

    if forecast_available:

        selected_forecast = forecast_df.copy()

        if selected_hospital != "All Hospitals":

            selected_forecast = selected_forecast[
                selected_forecast["Hospital"] == selected_hospital
            ]

        st.write(
            "Predicted medicine consumption for the next 7 days."
        )

        st.dataframe(
            selected_forecast,
            use_container_width=True,
            hide_index=True
        )

        total_demand = selected_forecast[
            "Predicted_Demand"
        ].sum()

        st.metric(
            "Total Predicted 7-Day Demand",
            f"{total_demand:.1f} units"
        )

        st.subheader("Predicted Demand Trend")

        chart_data = selected_forecast.pivot_table(
            index="Date",
            columns="Medicine",
            values="Predicted_Demand",
            aggfunc="sum"
        )

        st.line_chart(chart_data)

        st.caption(
            "Experimental forecast based on synthetic historical data."
        )

    else:

        st.warning("The ML model is unavailable.")

# ==========================================
# 11. STOCKOUT RISK PAGE
# ==========================================

elif page == "Stockout Risk":

    st.header("🚨 Smart Stockout Risk Analysis")

    if forecast_available:

        st.dataframe(
            risk_data[
                [
                    "Hospital",
                    "Medicine",
                    "Stock",
                    "Predicted_Demand",
                    "Projected_Stock",
                    "Stockout_Status"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        high_risk = risk_data[
            risk_data["Stockout_Status"] == "HIGH RISK"
        ]

        if not high_risk.empty:

            st.error("Potential stockouts detected!")

            st.dataframe(
                high_risk,
                use_container_width=True
            )

        else:

            st.success(
                "No potential stockouts detected by this demo rule."
            )

    else:

        st.warning("The ML model is unavailable.")

# ==========================================
# 12. REORDER RECOMMENDATIONS PAGE
# ==========================================

elif page == "Reorder Recommendations":

    st.header("📦 Smart Medicine Reorder Recommendations")

    if forecast_available:

        reorder_data = risk_data[
            risk_data["Suggested_Order"] > 0
        ]

        if not reorder_data.empty:

            st.warning(
                "Some medicines may require replenishment."
            )

            st.dataframe(
                reorder_data[
                    [
                        "Hospital",
                        "Medicine",
                        "Stock",
                        "Predicted_Demand",
                        "Projected_Stock",
                        "Suggested_Order",
                        "Reorder_Status"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.success(
                "No additional stock suggested by this demo rule."
            )

        st.caption(
            "The suggested quantity uses an illustrative "
            "7-day safety buffer. Human review is required."
        )

    else:

        st.warning("The ML model is unavailable.")

# ==========================================
# 13. CROSS-HOSPITAL REDISTRIBUTION PAGE
# ==========================================

elif page == "Redistribution":

    st.header("🔄 Cross-Hospital Redistribution")

    # Use the FULL inventory, not the filtered data.
    # This allows comparisons across hospitals.

    redistribution_data = inventory_all.copy()

    redistribution_data["Days_Left"] = (
        redistribution_data["Stock"] /
        redistribution_data["Daily_Usage"].replace(
            0, float("nan")
        )
    )

    suggestions = []

    for medicine in redistribution_data["Medicine"].unique():

        medicine_data = redistribution_data[
            redistribution_data["Medicine"] == medicine
        ]

        low_stock = medicine_data[
            medicine_data["Days_Left"] <= 5
        ]

        surplus_stock = medicine_data[
            medicine_data["Days_Left"] >= 15
        ].copy()

        surplus_stock["Potential_Surplus_Units"] = (
            surplus_stock["Stock"]
            - surplus_stock["Daily_Usage"] * 10
        ).clip(lower=0)

        surplus_stock = surplus_stock[
            surplus_stock["Potential_Surplus_Units"] > 0
        ]

        for _, receiver in low_stock.iterrows():

            for _, donor in surplus_stock.iterrows():

                if receiver["Hospital"] != donor["Hospital"]:

                    suggestions.append({
                        "Medicine": medicine,
                        "Hospital Needing Stock": receiver["Hospital"],
                        "Hospital With Possible Surplus": donor["Hospital"],
                        "Potential Surplus Units": int(
                            donor["Potential_Surplus_Units"]
                        ),
                        "Receiver Days Left": round(
                            receiver["Days_Left"], 1
                        ),
                        "Donor Days Left": round(
                            donor["Days_Left"], 1
                        )
                    })

    if suggestions:

        suggestions_df = pd.DataFrame(suggestions)

        st.write(
            "Potential redistribution opportunities across hospitals."
        )

        st.dataframe(
            suggestions_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No possible redistribution opportunities found."
        )

    st.caption(
        "Suggestions are preliminary. Check expiry, batch, "
        "storage conditions and approvals before any transfer."
    )

# ==========================================
# 14. DOWNLOAD REPORTS PAGE
# ==========================================

elif page == "Reports":

    st.header("📥 Download Hospital Risk Report")

    if forecast_available:

        report_columns = [
            "Hospital",
            "Medicine",
            "Stock",
            "Daily_Usage",
            "Predicted_Demand",
            "Projected_Stock",
            "Stockout_Status",
            "Suggested_Order",
            "Reorder_Status"
        ]

        report = risk_data[report_columns]

        csv_file = report.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Risk Report",
            data=csv_file,
            file_name="hospital_medicine_risk_report.csv",
            mime="text/csv"
        )

        st.success(
            "Your hospital risk report is ready!"
        )

    else:

        st.warning(
            "Generate the ML model before downloading the risk report."
        )

elif page == "Emergency Command Center":

    st.title("🚨 Hospital Emergency Command Center")

    st.write(
        "Central monitoring system for medicine inventory "
        "and hospital supply risks."
    )

    # Monitor ALL hospitals, not just the selected one
    command_data = inventory_all.copy()

    # Calculate remaining stock days
    command_data["Days_Left"] = (
        command_data["Stock"] /
        command_data["Daily_Usage"].replace(0, float("nan"))
    )

    # Add predicted demand from the ML model
    if forecast_available:

        demand_summary = forecast_df.groupby(
            ["Hospital", "Medicine"]
        )["Predicted_Demand"].sum().reset_index()

        command_data = command_data.merge(
            demand_summary,
            on=["Hospital", "Medicine"],
            how="left"
        )

        command_data["Predicted_Demand"] = (
            command_data["Predicted_Demand"].fillna(0)
        )

    else:
        command_data["Predicted_Demand"] = 0

    # Calculate projected stock
    command_data["Projected_Stock"] = (
        command_data["Stock"] -
        command_data["Predicted_Demand"]
    )

    # Classify emergency status
    def command_status(row):

        if (
            row["Projected_Stock"] <= 0
            or row["Days_Left"] <= 5
            or row["Expiry_Days"] <= 7
        ):
            return "CRITICAL"

        elif (
            row["Days_Left"] <= 15
            or row["Expiry_Days"] <= 30
        ):
            return "WARNING"

        else:
            return "SAFE"

    command_data["Command_Status"] = command_data.apply(
        command_status,
        axis=1
    )

    # Overall emergency metrics
    total_hospitals = command_data["Hospital"].nunique()

    critical_alerts = (
        command_data["Command_Status"] == "CRITICAL"
    ).sum()

    warning_alerts = (
        command_data["Command_Status"] == "WARNING"
    ).sum()

    hospitals_attention = command_data[
        command_data["Command_Status"] != "SAFE"
    ]["Hospital"].nunique()

    st.subheader("🌐 Network Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Hospitals Monitored", total_hospitals)
    col2.metric("Critical Alerts", int(critical_alerts))
    col3.metric("Warning Alerts", int(warning_alerts))
    col4.metric("Hospitals Needing Attention", hospitals_attention)

    st.divider()

    # Hospital-wise summary
    st.subheader("🏥 Hospital Status Monitor")

    hospital_summary = command_data.groupby("Hospital").agg(
        Total_Medicines=("Medicine", "count"),
        Critical_Alerts=(
            "Command_Status",
            lambda x: (x == "CRITICAL").sum()
        ),
        Warning_Alerts=(
            "Command_Status",
            lambda x: (x == "WARNING").sum()
        )
    ).reset_index()

    def hospital_status(row):

        if row["Critical_Alerts"] > 0:
            return "CRITICAL"
        elif row["Warning_Alerts"] > 0:
            return "WARNING"
        else:
            return "SAFE"

    hospital_summary["Hospital_Status"] = (
        hospital_summary.apply(hospital_status, axis=1)
    )

    st.dataframe(
        hospital_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Emergency medicine alerts
    st.subheader("⚠️ Medicine Emergency Alerts")

    emergency_medicines = command_data[
        command_data["Command_Status"] != "SAFE"
    ].sort_values(
        by="Days_Left",
        ascending=True
    )

    if not emergency_medicines.empty:

        st.dataframe(
            emergency_medicines[
                [
                    "Hospital",
                    "Medicine",
                    "Stock",
                    "Days_Left",
                    "Predicted_Demand",
                    "Projected_Stock",
                    "Command_Status"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("All monitored medicine records are currently SAFE.")

    st.caption(
        "Emergency monitoring uses experimental forecasts "
        "and synthetic demonstration data. Verify alerts before action."
    )

elif page == "Expiry Rescue Mission":

    st.title("💊 Expiry Rescue Mission")

    st.write(
        "Identify medicines approaching expiry and find "
        "possible redistribution opportunities."
    )

    rescue_data = inventory_all.copy()

    # Calculate stock coverage
    rescue_data["Days_Left"] = (
        rescue_data["Stock"] /
        rescue_data["Daily_Usage"].replace(0, float("nan"))
    )

    # Identify medicines approaching expiry
    expiring_medicines = rescue_data[
        (rescue_data["Expiry_Days"] > 0) &
        (rescue_data["Expiry_Days"] <= 30)
    ].copy()

    st.subheader("⏳ Medicines Approaching Expiry")

    col1, col2 = st.columns(2)

    col1.metric(
        "Medicines Near Expiry",
        len(expiring_medicines)
    )

    col2.metric(
        "Hospitals Affected",
        expiring_medicines["Hospital"].nunique()
    )

    if not expiring_medicines.empty:

        st.dataframe(
            expiring_medicines[
                [
                    "Hospital",
                    "Medicine",
                    "Stock",
                    "Daily_Usage",
                    "Expiry_Days",
                    "Days_Left"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No medicines approaching expiry were found.")

    st.divider()

    # Find possible transfer opportunities
    st.subheader("🔄 Potential Expiry Rescue Transfers")

    suggestions = []

    for _, donor in expiring_medicines.iterrows():

        # Donor should retain a 10-day stock buffer
        donor_surplus = (
            donor["Stock"] -
            donor["Daily_Usage"] * 10
        )

        if donor_surplus <= 0:
            continue

        # Find another hospital needing the same medicine
        receivers = rescue_data[
            (rescue_data["Medicine"] == donor["Medicine"]) &
            (rescue_data["Hospital"] != donor["Hospital"]) &
            (rescue_data["Days_Left"] <= 5) &
            (rescue_data["Daily_Usage"] > 0)
        ]

        for _, receiver in receivers.iterrows():

            receiver_need = (
                receiver["Daily_Usage"] * 10 -
                receiver["Stock"]
            )

            transfer_quantity = min(
                donor_surplus,
                receiver_need
            )

            if transfer_quantity > 0:

                suggestions.append({
                    "Medicine": donor["Medicine"],
                    "From Hospital": donor["Hospital"],
                    "To Hospital": receiver["Hospital"],
                    "Expiry In (Days)": int(donor["Expiry_Days"]),
                    "Suggested Transfer Units": int(transfer_quantity)
                })

    if suggestions:

        suggestions_df = pd.DataFrame(suggestions)

        st.success(
            f"{len(suggestions)} potential transfer opportunities found!"
        )

        st.dataframe(
            suggestions_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No suitable expiry rescue opportunities found "
            "using the current demo rules."
        )

    st.caption(
        "These are preliminary suggestions using synthetic inventory "
        "data. Verify batch expiry dates, storage conditions, "
        "medicine quality and approvals before any transfer."
    )

elif page == "Demand Spike Detector":

    st.title("📈 Medicine Demand Spike Detector")

    st.write(
        "Identify unusual increases in medicine consumption "
        "across hospitals."
    )

    # Load historical demand data
    demand_data = pd.read_csv("demand_history.csv")

    demand_data["Date"] = pd.to_datetime(
        demand_data["Date"]
    )

    # Sort records by hospital, medicine and date
    demand_data = demand_data.sort_values(
        ["Hospital", "Medicine", "Date"]
    )

    st.subheader("⚙️ Detection Settings")

    spike_threshold = st.slider(
        "Demand increase threshold (%)",
        min_value=10,
        max_value=200,
        value=30,
        step=10
    )

    spike_records = []

    # Analyse each hospital and medicine separately
    for (hospital, medicine), group in demand_data.groupby(
        ["Hospital", "Medicine"]
    ):

        group = group.sort_values("Date")

        if len(group) < 14:
            continue

        previous_7 = group["Units_Used"].iloc[-14:-7]
        recent_7 = group["Units_Used"].iloc[-7:]

        previous_average = previous_7.mean()
        recent_average = recent_7.mean()

        if previous_average <= 0:
            continue

        percentage_increase = (
            (recent_average - previous_average)
            / previous_average
        ) * 100

        spike_records.append({
            "Hospital": hospital,
            "Medicine": medicine,
            "Previous Daily Average": round(previous_average, 2),
            "Recent Daily Average": round(recent_average, 2),
            "Demand Increase (%)": round(percentage_increase, 2),
            "Spike Status": (
                "SPIKE DETECTED"
                if percentage_increase >= spike_threshold
                else "NORMAL"
            )
        })

    spike_df = pd.DataFrame(spike_records)

    st.divider()

    if not spike_df.empty:

        detected_spikes = spike_df[
            spike_df["Spike Status"] == "SPIKE DETECTED"
        ].sort_values(
            "Demand Increase (%)",
            ascending=False
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Hospitals Analysed",
            spike_df["Hospital"].nunique()
        )

        col2.metric(
            "Medicines Analysed",
            spike_df["Medicine"].nunique()
        )

        col3.metric(
            "Demand Spikes",
            len(detected_spikes)
        )

        st.subheader("🚨 Detected Demand Spikes")

        if not detected_spikes.empty:

            st.warning(
                "Unusual medicine demand increases detected!"
            )

            st.dataframe(
                detected_spikes,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.success(
                "No demand spikes detected using the selected threshold."
            )

        st.subheader("📊 Complete Demand Analysis")

        st.dataframe(
            spike_df,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            spike_df.set_index("Medicine")[
                "Demand Increase (%)"
            ]
        )

    else:

        st.warning(
            "Not enough historical data to perform spike detection."
        )

    st.caption(
        "Experimental anomaly detection using historical demo data. "
        "A demand increase is an alert for investigation, not proof "
        "of an emergency."
    )

elif page == "HMI AI Assistant":

    st.title("🤖 HMI AI Assistant")
    st.write("Ask questions about hospital medicine inventory.")

    assistant_data = inventory_all.copy()

    assistant_data["Days_Left"] = (
        assistant_data["Stock"] /
        assistant_data["Daily_Usage"].replace(0, float("nan"))
    )

    question = st.text_input(
        "Ask HMI Assistant",
        placeholder="Example: Which medicines are critical?"
    )

    if st.button("Ask Assistant"):

        q = question.lower()

        if "critical" in q or "stockout" in q:

            result = assistant_data[
                assistant_data["Days_Left"] <= 5
            ]

            st.subheader("🚨 Critical Medicines")

            if result.empty:
                st.success("No critical medicines found.")
            else:
                st.dataframe(
                    result[["Hospital", "Medicine", "Stock", "Days_Left"]],
                    use_container_width=True
                )

        elif "expir" in q:

            result = assistant_data[
                (assistant_data["Expiry_Days"] > 0) &
                (assistant_data["Expiry_Days"] <= 30)
            ]

            st.subheader("⚠️ Medicines Near Expiry")

            if result.empty:
                st.success("No medicines near expiry found.")
            else:
                st.dataframe(
                    result[["Hospital", "Medicine", "Stock", "Expiry_Days"]],
                    use_container_width=True
                )

        elif "hospital" in q:

            st.subheader("🏥 Hospital Inventory")

            summary = assistant_data.groupby("Hospital").agg(
                Total_Medicines=("Medicine", "count"),
                Total_Stock=("Stock", "sum")
            ).reset_index()

            st.dataframe(summary, use_container_width=True)

        elif "total" in q or "stock" in q:

            total_stock = assistant_data["Stock"].sum()

            st.metric("Total Medicine Stock", int(total_stock))

        else:
            st.info(
                "I can answer questions about critical medicines, "
                "expiry, hospitals and total stock. Try asking one of these!"
            )


elif page == "Crisis Simulator":

    st.title("🚨 What-If Crisis Simulator")
    st.write("Simulate emergency situations and understand their impact on medicine inventory.")

    st.subheader("Configure Your Crisis")

    demand_increase = st.slider(
        "Expected increase in medicine demand (%)",
        min_value=0,
        max_value=200,
        value=50,
        step=10
    )

    supply_delay = st.slider(
        "Supplier delivery delay (days)",
        min_value=0,
        max_value=30,
        value=5
    )

    st.info("Adjust the sliders to simulate different hospital crisis situations.")

    if forecast_available and not risk_data.empty:

        st.subheader("📊 Crisis Impact Analysis")

        scenario = risk_data.copy()

        # Calculate average predicted daily demand
        scenario["Daily_Predicted_Demand"] = (
            scenario["Predicted_Demand"] / 7
        )

        # Apply demand increase and delivery delay
        simulation_days = 7 + supply_delay

        scenario["Crisis_Demand"] = (
            scenario["Daily_Predicted_Demand"]
            * (1 + demand_increase / 100)
            * simulation_days
        )

        # Calculate remaining stock
        scenario["Remaining_Stock"] = (
            scenario["Stock"] - scenario["Crisis_Demand"]
        )

        # Identify medicines at risk
        scenario["Crisis_Status"] = scenario[
            "Remaining_Stock"
        ].apply(
            lambda x: "CRITICAL" if x <= 0
            else "WARNING" if x < 10
            else "SAFE"
        )

        # Calculate additional stock needed
        scenario["Extra_Stock_Needed"] = (
            -scenario["Remaining_Stock"]
        ).clip(lower=0).apply(lambda x: round(x))

        # Display results
        critical = (
            scenario["Crisis_Status"] == "CRITICAL"
        ).sum()

        warning = (
            scenario["Crisis_Status"] == "WARNING"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Critical Medicines", int(critical))
        col2.metric("Warning Medicines", int(warning))
        col3.metric(
            "Total Extra Stock Needed",
            int(scenario["Extra_Stock_Needed"].sum())
        )

        st.subheader("Medicine-wise Crisis Results")

        st.dataframe(
            scenario[
                [
                    "Hospital",
                    "Medicine",
                    "Stock",
                    "Crisis_Demand",
                    "Remaining_Stock",
                    "Crisis_Status",
                    "Extra_Stock_Needed"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning(
            "The demand forecasting model is unavailable "
            "or no matching inventory records were found."
        )


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "Hospital Medicine Intelligence | Hackathon Prototype | "
    "Experimental predictions using synthetic data"
)

