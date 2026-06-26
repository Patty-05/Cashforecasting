import pandas as pd
from load_data import open_inv, payments, clearance


# ----------------------------
# normalize helper
# ----------------------------
def normalize(col):
    col = col.astype(str)
    col = col.str.strip().str.lower()
    col = col.str.lstrip("0")
    col = col.replace("nan", "")
    return col


# ----------------------------
# aging bucket
# ----------------------------
def bucket(x):
    if pd.isna(x):
        return None
    elif x <= 0:
        return "current"
    elif x <= 30:
        return "1_30"
    elif x <= 60:
        return "31_60"
    elif x <= 90:
        return "61_90"
    else:
        return "90_plus"


# ----------------------------
# normalize key columns
# ----------------------------
for df in [open_inv, payments, clearance]:

    if "customer" in df.columns:
        df["customer"] = normalize(df["customer"])

    if "document_number" in df.columns:
        df["document_number"] = normalize(df["document_number"])

    if "company_code" in df.columns:
        df["company_code"] = normalize(df["company_code"])


# ----------------------------
# rename days_1 if needed
# ----------------------------
for df in [open_inv, payments, clearance]:

    if "days_1" in df.columns:
        df.rename(
            columns={"days_1": "payment_days"},
            inplace=True
        )


# ----------------------------
# merge keys
# ----------------------------
keys = [
    "company_code",
    "document_number"
]

print("\nOPEN SAMPLE KEYS")
print(
    open_inv[
        ["company_code","document_number"]
    ].head(10)
)

print("\nPAYMENT SAMPLE KEYS")
print(
    payments[
        ["company_code","document_number"]
    ].head(10)
)

# ----------------------------
# merge
# ----------------------------
print("open_df",open_inv.shape)
print("payment_df: ",payments.shape)


master = open_inv.merge(
    payments,
    on=keys,
    how="left",
    suffixes=("_open", "_payment")
)

print("\n========== MERGE CHECK ==========")

print("Open rows:", len(open_inv))
print("Payment rows:", len(payments))
print("Merged rows:", len(master))

payment_cols = [
    c for c in master.columns
    if "_payment" in c
]

for col in payment_cols[:5]:
    print(
        col,
        "non-null:",
        master[col].notna().sum()
    )

master = master.merge(
    clearance,
    on=keys,
    how="left",
    suffixes=("", "_clear")
)

print("merged",master.shape)
print("\nMerged columns:")


# ----------------------------
# verify
# ----------------------------
print("\nMERGE COMPLETE")
print(master.shape)

print(
    master[
        [
            "document_number"
        ]
    ].head()
)


# ----------------------------
# use open invoice columns
# ----------------------------
master["posting_date"] = pd.to_datetime(
    master["posting_date_open"],
    errors="coerce"
)

master["baseline_payment_date"] = pd.to_datetime(
    master["baseline_payment_date_open"],
    errors="coerce"
)


# ----------------------------
# due date
# ----------------------------
master["due_date"] = (
    master["baseline_payment_date"]
    +
    pd.to_timedelta(
        master["payment_days_open"],
        unit="D"
    )
)


# ----------------------------
# aging
# ----------------------------
today = pd.Timestamp.today()

master["invoice_age"] = (
    today - master["posting_date"]
).dt.days

master["overdue_days"] = (
    today - master["due_date"]
).dt.days

master["aging_bucket"] = (
    master["overdue_days"]
    .apply(bucket)
)


# ----------------------------
# customer summary
# ----------------------------
customer_summary = (
    master
    .groupby("customer_open")
    .agg({
        "amount_open": "sum",
        "document_number": "count",
        "overdue_days": "mean"
    })
    .reset_index()
)


# ----------------------------
# print sample
# ----------------------------
print("\nCustomer summary")
print(customer_summary.head())


print("\nMaster sample")
print(
    master[
        [
            "customer_open",
            "document_number",
            "amount_open",
            "posting_date",
            "due_date",
            "overdue_days",
            "aging_bucket"
        ]
    ]
    .head(20)
)
# ==========================================
# DEBUG SECTION
# ==========================================

print("\n========== DATASET SHAPES ==========")
print("Open:", open_inv.shape)
print("Payment:", payments.shape)
print("Clearance:", clearance.shape)

print("\n========== OPEN COLUMNS ==========")
print(list(open_inv.columns))

print("\n========== PAYMENT COLUMNS ==========")
print(list(payments.columns))

print("\n========== CLEARANCE COLUMNS ==========")
print(list(clearance.columns))

print("\n========== PAYMENT SAMPLE ==========")
print(payments.head())

print("\n========== MERGED SHAPE ==========")
print(master.shape)

print("\n========== MERGED COLUMNS ==========")
print(list(master.columns))

# Check which payment-related columns survived
payment_cols = [c for c in master.columns if "payment" in c.lower()]
print("\n========== PAYMENT COLUMNS IN MASTER ==========")
print(payment_cols)

# Count non-null values
for col in payment_cols:
    print(f"{col}: {master[col].notna().sum()} non-null")

# ----------------------------
# save
# ----------------------------
master.to_excel(
    "output/master_table.xlsx",
    index=False
)

customer_summary.to_excel(
    "output/customer_summary.xlsx",
    index=False
)

print("\nSaved to output/")