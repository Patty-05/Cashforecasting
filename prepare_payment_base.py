import pandas as pd
import os
os.makedirs("output",exist_ok=True)
# -----------------------
# LOAD
# -----------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

print("Loaded:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

# -----------------------
# OPTIONAL FEATURES
# -----------------------
optional = [
    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",
]

for col in optional:
    if col not in df.columns:
        df[col] = 0

# -----------------------
# INSPECT DATE COLUMNS
# -----------------------
check_cols = [
    "due_date",
    "clearing_date",
    "baseline_payment_date_payment",
    "payment_days",
]

print("\nSample values:")

for c in check_cols:
    if c in df.columns:
        print(f"\n{c}")
        print(df[c].head(10))

# -----------------------
# TRY EXCEL DATE CONVERSION
# -----------------------
for col in [
    "due_date",
    "clearing_date",
    "baseline_payment_date_payment",
]:
    if col in df.columns:

        # numeric Excel serial date
        if pd.api.types.is_numeric_dtype(df[col]):

            df[col] = pd.to_datetime(
                df[col],
                unit="D",
                origin="1899-12-30",
                errors="coerce"
            )

        else:

            df[col] = pd.to_datetime(
                df[col],
                errors="coerce"
            )

# -----------------------
# INSPECT SAMPLE VALUES
# -----------------------
print("\nRaw clearing_date:")
print(df["clearing_date"].head(20))

print("\nRaw baseline_payment_date_payment:")
print(df["baseline_payment_date_payment"].head(20))

print("\nRaw payment_days:")
print(df["payment_days"].head(20))

print("\nposting_date_payment:")
print(df["posting_date_payment"].head(20))

print("\ndocument_date_payment:")
print(df["document_date_payment"].head(20))

print("\nentry_date_payment:")
print(df["entry_date_payment"].head(20))
# -----------------------
# DATE CONVERSION
# -----------------------
for col in ["due_date", "clearing_date"]:

    if pd.api.types.is_numeric_dtype(df[col]):

        df[col] = pd.to_datetime(
            df[col],
            unit="D",
            origin="1899-12-30",
            errors="coerce"
        )

    else:

        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )

# -----------------------
# CALCULATE TARGET
# -----------------------
df["days_to_pay"] = (
    df["clearing_date"]
    - df["due_date"]
).dt.days

print("\nCalculated days_to_pay:")
print(df["days_to_pay"].head(20))

print(
    "\nValid target rows:",
    df["days_to_pay"].notna().sum()
)

# -----------------------
# CLEAN
# -----------------------
df = df[
    df["days_to_pay"].notna()
]

# remove weird extremes
df = df[
    (df["days_to_pay"] >= -60)
    &
    (df["days_to_pay"] <= 365)
]

print(
    "After filter:",
    df.shape
)

# -----------------------
# KEEP MODEL COLUMNS
# -----------------------
cols = [
    "customer_open",
    "amount_open",
    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",
    "days_to_pay",
]

cols = [
    c for c in cols
    if c in df.columns
]

df = df[cols]

# -----------------------
# SAVE
# -----------------------
df.to_excel(
    "output/payment_model_base.xlsx",
    index=False
)

print(
    "\nSaved payment_model_base.xlsx"
)

print(df.head())