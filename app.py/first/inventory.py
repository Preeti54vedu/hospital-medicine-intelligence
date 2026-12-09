import pandas as pd

# Read hospital inventory
data = pd.read_csv("inventory.csv")

# Display inventory
print("HOSPITAL MEDICINE INVENTORY")
print(data)

# Calculate remaining stock days
data["Days_Left"] = data["Stock"] / data["Daily_Usage"]

print("\nSTOCK PREDICTION")
print(data[["Hospital", "Medicine", "Days_Left"]])

print("\nLOW STOCK ALERTS")

for index, row in data.iterrows():

    if row["Days_Left"] <= 5:

        print(
            row["Hospital"],
            "-",
            row["Medicine"],
            "- CRITICAL STOCK!"
        )

print("\nMEDICINE EXPIRY ALERTS")

for index, row in data.iterrows():

    if row["Expiry_Days"] <= 7:
        expiry_status = "URGENT EXPIRY"

    elif row["Expiry_Days"] <= 30:
        expiry_status = "EXPIRING SOON"

    else:
        expiry_status = "SAFE"

    print(
        row["Hospital"],
        "-",
        row["Medicine"],
        "-",
        expiry_status
    )
