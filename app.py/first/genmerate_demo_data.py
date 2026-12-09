
import pandas as pd
import random
from datetime import date, timedelta

random.seed(42)

hospitals = ["Hospital A", "Hospital B", "Hospital C"]

medicines = {
    "Paracetamol": 50,
    "ORS": 30,
    "Cetirizine": 20
}

records = []

start_date = date(2026, 10, 1)

for hospital in hospitals:

    for medicine, base_usage in medicines.items():

        for day in range(30):

            current_date = start_date + timedelta(days=day)

            usage = max(
                1,
                base_usage + random.randint(-8, 8)
            )

            records.append({
                "Date": current_date,
                "Hospital": hospital,
                "Medicine": medicine,
                "Units_Used": usage
            })

data = pd.DataFrame(records)

data.to_csv("demand_history.csv", index=False)

print("Demo historical dataset created!")
print("Total records:", len(data))
print(data.head())
