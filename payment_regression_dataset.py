import pandas as pd

# ------------------
# LOAD
# ------------------
df = pd.read_excel(
    "data/combined_output.xlsx"
)

# ------------------
# DATES
# ------------------
df["Posting Date"] = pd.to_datetime(
    df["Posting Date"],
    errors="coerce"
)

df["Clearing date"] = pd.to_datetime(
    df["Clearing date"],
    errors="coerce"
)

# ------------------
# TARGET
# ------------------
df["days_to_clear"] = (
    df["Clearing date"]
    -
    df["Posting Date"]
).dt.days

# ------------------
# REMOVE BAD RECORDS
# ------------------
df = df.dropna(
    subset=["days_to_clear"]
)

# remove extreme outliers
df = df[
    (df["days_to_clear"] >= 0)
    &
    (df["days_to_clear"] <= 365)
]

print(df["days_to_clear"].describe())

# ------------------
# SAVE
# ------------------
df.to_excel(
    "output/payment_regression_dataset.xlsx",
    index=False
)

print(
    "\nSaved payment_regression_dataset.xlsx"
)