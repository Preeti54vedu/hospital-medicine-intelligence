"""Pure inventory rules, kept separate from the UI so they can be tested."""
import pandas as pd

KEYS = ["Hospital", "Medicine"]


def add_status(inventory):
    """Add days of stock left and a SAFE / WARNING / CRITICAL status."""
    df = inventory.copy()
    df["Days_Left"] = df["Stock"] / df["Daily_Usage"].replace(0, float("nan"))
    df["Status"] = "SAFE"
    df.loc[(df["Days_Left"] <= 15) | (df["Expiry_Days"] <= 30), "Status"] = "WARNING"
    df.loc[(df["Days_Left"] <= 5) | (df["Expiry_Days"] <= 7), "Status"] = "CRITICAL"
    return df


def forecast(model, histories, last_date, days=7):
    """Forecast demand with one batched model call per day."""
    series = {key: list(values) for key, values in histories.items()}
    rows = []
    for date in pd.date_range(last_date + pd.Timedelta(days=1), periods=days):
        batch = pd.DataFrame([
            {"Hospital": h, "Medicine": m, "Day": date.day, "Weekday": date.weekday(),
             "Recent_7_Day_Avg": sum(v[-7:]) / len(v[-7:])}
            for (h, m), v in series.items()])
        for key, value in zip(series, model.predict(batch)):
            value = max(0.0, float(value))
            series[key].append(value)
            rows.append({"Date": date.date(), "Hospital": key[0], "Medicine": key[1],
                         "Predicted_Demand": round(value, 2)})
    return pd.DataFrame(rows)


def stock_risk(inventory, predictions):
    """Compare stock with 7-day demand. Without a forecast, use recorded daily usage."""
    totals = predictions.groupby(KEYS, as_index=False)["Predicted_Demand"].sum()
    df = add_status(inventory).merge(totals, on=KEYS, how="left")
    df["Demand_Source"] = df["Predicted_Demand"].notna().map(
        {True: "ML forecast", False: "Recorded usage"})
    df["Predicted_Demand"] = df["Predicted_Demand"].fillna(df["Daily_Usage"] * 7)
    df["Projected_Stock"] = df["Stock"] - df["Predicted_Demand"]
    df["Stockout_Status"] = "SAFE"
    df.loc[df["Days_Left"] <= 10, "Stockout_Status"] = "WARNING"
    df.loc[df["Projected_Stock"] <= 0, "Stockout_Status"] = "HIGH RISK"
    df.loc[df["Projected_Stock"] <= 0, "Status"] = "CRITICAL"
    df["Suggested_Order"] = (df["Daily_Usage"] * 7 - df["Projected_Stock"]).clip(lower=0).round().astype(int)
    return df


def transfers(inventory, expiring_only=False):
    """Suggest transfers. Donors keep 10 days of stock; no unit is promised twice."""
    df = add_status(inventory)
    spare = (df["Stock"] - df["Daily_Usage"] * 10).clip(lower=0)
    eligible = df["Expiry_Days"] > (0 if expiring_only else 7)
    if expiring_only:
        eligible &= df["Expiry_Days"] <= 30
    rows = []
    for _, receiver in df[df["Days_Left"] <= 5].iterrows():
        need = receiver["Daily_Usage"] * 10 - receiver["Stock"]
        donors = df[eligible & (df["Medicine"] == receiver["Medicine"])
                    & (df["Hospital"] != receiver["Hospital"])]
        for i, donor in donors.sort_values("Expiry_Days").iterrows():
            units = int(min(need, spare[i]))
            if units > 0:
                spare[i] -= units
                need -= units
                rows.append({"Medicine": donor["Medicine"], "From": donor["Hospital"],
                             "To": receiver["Hospital"], "Units": units,
                             "Expiry_Days": int(donor["Expiry_Days"])})
    return pd.DataFrame(rows)


def spikes(history, threshold):
    """Compare the last 7 days of use with the 7 days before."""
    rows = []
    for (hospital, medicine), group in history.sort_values("Date").groupby(KEYS):
        used = group["Units_Used"]
        if len(used) < 14 or used.iloc[-14:-7].mean() <= 0:
            continue
        change = (used.iloc[-7:].mean() / used.iloc[-14:-7].mean() - 1) * 100
        rows.append({"Hospital": hospital, "Medicine": medicine, "Change_%": round(change, 1),
                     "Status": "SPIKE" if change >= threshold else "NORMAL"})
    return pd.DataFrame(rows)


def crisis(risk, increase_pct, delay_days):
    """Simulate higher demand over one week plus a delivery delay."""
    df = risk.copy()
    df["Crisis_Demand"] = df["Predicted_Demand"] / 7 * (1 + increase_pct / 100) * (7 + delay_days)
    df["Remaining_Stock"] = df["Stock"] - df["Crisis_Demand"]
    df["Crisis_Status"] = df["Remaining_Stock"].map(
        lambda x: "CRITICAL" if x <= 0 else "WARNING" if x < 10 else "SAFE")
    df["Extra_Stock_Needed"] = (-df["Remaining_Stock"]).clip(lower=0).round().astype(int)
    return df
