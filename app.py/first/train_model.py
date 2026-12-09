

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# 1. Load historical demand data
data = pd.read_csv("demand_history.csv")
data["Date"] = pd.to_datetime(data["Date"])

# 2. Sort data by hospital, medicine and date
data = data.sort_values(
    ["Hospital", "Medicine", "Date"]
)

# 3. Calculate the average usage of the previous 7 days
data["Recent_7_Day_Avg"] = (
    data.groupby(["Hospital", "Medicine"])["Units_Used"]
    .transform(
        lambda s: s.shift(1).rolling(7).mean()
    )
)

# Remove rows where 7 days of previous history are unavailable
data = data.dropna().copy()

# 4. Create date-related features
data["Day"] = data["Date"].dt.day
data["Weekday"] = data["Date"].dt.weekday

# 5. Select input features and target
features = [
    "Hospital",
    "Medicine",
    "Day",
    "Weekday",
    "Recent_7_Day_Avg"
]

X = data[features]
y = data["Units_Used"]

# 6. Convert hospital and medicine names into numbers
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            ["Hospital", "Medicine"]
        ),
        (
            "numbers",
            "passthrough",
            ["Day", "Weekday", "Recent_7_Day_Avg"]
        )
    ]
)

# 7. Create the ML model
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    )
])


# 8. Train the model
model.fit(X, y)

print("Multi-hospital model trained successfully!")

# 9. Save the model and historical usage
histories = {
    (hospital, medicine): group.sort_values("Date")[
        "Units_Used"
    ].astype(float).tolist()
    for (hospital, medicine), group in
    pd.read_csv("demand_history.csv").groupby(
        ["Hospital", "Medicine"]
    )
}

bundle = {
    "model": model,
    "last_date": pd.to_datetime(
        pd.read_csv("demand_history.csv")["Date"]
    ).max(),
    "histories": histories
}

joblib.dump(bundle, "medicine_demand_model.pkl")

print("Model saved successfully!")
print("Hospitals:", len(set(data["Hospital"])))
print("Medicines:", len(set(data["Medicine"])))
print("Training records:", len(data))
