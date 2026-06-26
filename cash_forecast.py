import pandas as pd
from catboost import CatBoostRegressor

# ==================================================
# LOAD OPEN INVOICE DATA
# ==================================================
open_invoice_path = r"data/bsid - Open inv 20 may.XLSX"

df = pd.read_excel(open_invoice_path)

print("\nOpen Invoice Shape:", df.shape)

# ==================================================
# LOAD HISTORICAL PAYMENT DATA
# ==================================================
history = pd.read_excel(
    "output/payment_regression_dataset.xlsx"
)

# ==================================================
# CREATE LATE PAYMENT FLAG
# ==================================================
history["late_payment"] = (
    history["days_to_clear"] >
    history["Days 1"]
).astype(int)

# ==================================================
# NORMALIZE CUSTOMER KEY
# ==================================================
history["Customer"] = (
    history["Customer"]
    .astype(str)
    .str.strip()
)

# ==================================================
# CUSTOMER FEATURES
# ==================================================
customer_features = (
    history.groupby("Customer")
    .agg(
        cust_avg_days=("days_to_clear", "mean"),
        cust_median_days=("days_to_clear", "median"),
        cust_total_invoices=("days_to_clear", "count"),
        cust_avg_amount=("Amount", "mean"),
        cust_late_rate=("late_payment", "mean")
    )
    .reset_index()
)

print(
    "\nDuplicate customers:",
    customer_features["Customer"].duplicated().sum()
)

# ==================================================
# NORMALIZE OPEN INVOICE CUSTOMER
# ==================================================
df["customer"] = (
    df["customer"]
    .astype(str)
    .str.strip()
)

# ==================================================
# MERGE CUSTOMER FEATURES
# ==================================================
df = df.merge(
    customer_features,
    left_on="customer",
    right_on="Customer",
    how="left"
)

print("\nAfter Merge:", df.shape)

# ==================================================
# REMOVE DUPLICATE CUSTOMER COLUMN
# ==================================================
if "Customer" in df.columns:
    df.drop(columns=["Customer"], inplace=True)

# ==================================================
# RENAME COLUMNS TO MATCH TRAINING
# ==================================================
df.rename(
    columns={
        "customer": "Customer",
        "fiscal_year": "Fiscal Year",
        "posting_period": "Posting period",
        "posting_key": "Posting Key",
        "document_type": "Document Type",
        "amount": "Amount",
        "payment_days": "Days 1",
        "currency": "Currency",
        "posting_date": "Posting Date"
    },
    inplace=True
)

# ==================================================
# FILL MISSING CUSTOMER FEATURES
# ==================================================
for col in [
    "cust_avg_days",
    "cust_median_days",
    "cust_total_invoices",
    "cust_avg_amount",
    "cust_late_rate"
]:
    df[col] = df[col].fillna(
        customer_features[col].median()
    )

# ==================================================
# DATA TYPE CLEANING
# ==================================================
cat_cols = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Posting Key",
    "Document Type",
    "Currency"
]

for col in cat_cols:
    df[col] = (
        df[col]
        .astype(str)
        .fillna("Unknown")
    )

num_cols = [
    "Amount",
    "Days 1",
    "cust_avg_days",
    "cust_median_days",
    "cust_total_invoices",
    "cust_avg_amount",
    "cust_late_rate"
]

for col in num_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)

# ==================================================
# FEATURES
# ==================================================
features = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Posting Key",
    "Document Type",
    "Amount",
    "Days 1",
    "Currency",
    "cust_avg_days",
    "cust_median_days",
    "cust_total_invoices",
    "cust_avg_amount",
    "cust_late_rate"
]

print("\nFeature Columns:")
print(df[features].columns.tolist())

# ==================================================
# LOAD MODEL
# ==================================================
model = CatBoostRegressor()

model.load_model(
    "models/payment_date_catboost.cbm"
)

# ==================================================
# PREDICT
# ==================================================
df["predicted_days_to_clear"] = model.predict(
    df[features]
)

# ==================================================
# EXPECTED PAYMENT DATE
# ==================================================
df["Posting Date"] = pd.to_datetime(
    df["Posting Date"],
    errors="coerce"
)

df["expected_payment_date"] = (
    df["Posting Date"]
    +
    pd.to_timedelta(
        df["predicted_days_to_clear"],
        unit="D"
    )
)

# ==================================================
# COLLECTION BUCKETS
# ==================================================
today = pd.Timestamp.today()

df["days_until_collection"] = (
    df["expected_payment_date"]
    -
    today
).dt.days

def bucket(x):

    if pd.isna(x):
        return "Unknown"

    elif x <= 30:
        return "0-30"

    elif x <= 60:
        return "31-60"

    elif x <= 90:
        return "61-90"

    else:
        return "90+"

df["forecast_bucket"] = (
    df["days_until_collection"]
    .apply(bucket)
)

# ==================================================
# CASH FORECAST
# ==================================================
forecast = (
    df.groupby("forecast_bucket")["Amount"]
    .sum()
    .reset_index()
)

forecast = forecast.sort_values(
    "forecast_bucket"
)

print("\n========== CASH FORECAST ==========")
print(forecast)

# ==================================================
# SAVE OUTPUTS
# ==================================================
df.to_excel(
    "output/open_invoice_predictions.xlsx",
    index=False
)

forecast.to_excel(
    "output/cash_forecast.xlsx",
    index=False
)

print("\nSaved:")
print("output/open_invoice_predictions.xlsx")
print("output/cash_forecast.xlsx")