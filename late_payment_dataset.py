import pandas as pd

# -------------------------
# LOAD
# -------------------------
combined_output = r"data/combined_output.XLSX"
df = pd.read_excel(combined_output)

# -------------------------
# DATES
# -------------------------
df["Posting Date"] = pd.to_datetime(
    df["Posting Date"],
    errors="coerce"
)

df["Clearing date"] = pd.to_datetime(
    df["Clearing date"],
    errors="coerce"
)

# -------------------------
# TARGET
# -------------------------
df["days_to_clear"] = (
    df["Clearing date"]
    -
    df["Posting Date"]
).dt.days

df["Days 1"] = pd.to_numeric(
    df["Days 1"],
    errors="coerce"
)

# remove bad rows
df = df.dropna(
    subset=[
        "days_to_clear",
        "Days 1"
    ]
)

# -------------------------
# LATE FLAG
# -------------------------
df["late_payment"] = (
    df["days_to_clear"]
    >
    df["Days 1"]
).astype(int)

# -------------------------
# CHECK DISTRIBUTION
# -------------------------
print("\nLate Payment Distribution")

print(
    df["late_payment"]
    .value_counts()
)

print(
    "\nPercentage:"
)

print(
    df["late_payment"]
    .value_counts(normalize=True)
    * 100
)

# -------------------------
# SAVE
# -------------------------
df.to_excel(
    "output/late_payment_dataset.xlsx",
    index=False
)

print(
    "\nSaved late_payment_dataset.xlsx"
)