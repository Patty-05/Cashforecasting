import pandas as pd
from clean_columns import clean_columns
from data_processing import convert_dates


# ----------------------------
# File paths
# ----------------------------
open_invoice_path = r"data/bsid - Open inv 20 may.XLSX"
payments_path = r"data/bsid - payments 20 may.XLSX"
clearance_path = r"data/bsad - payments clearence as of 1 apr 2023 20 May.XLSX"


# ----------------------------
# Load files
# ----------------------------
open_inv = pd.read_excel(open_invoice_path)
payments = pd.read_excel(payments_path)
clearance = pd.read_excel(clearance_path)


# ----------------------------
# Clean column names
# ----------------------------
open_inv = clean_columns(open_inv)
payments = clean_columns(payments)
clearance = clean_columns(clearance)


# ----------------------------
# Date columns
# ----------------------------
date_cols = [
    "posting_date",
    "document_date",
    "entry_date",
    "baseline_payment_date",
    "clearing_date"
]


# ----------------------------
# Convert dates
# ----------------------------
open_inv = convert_dates(open_inv, date_cols)
payments = convert_dates(payments, date_cols)
clearance = convert_dates(clearance, date_cols)


# ----------------------------
# Quick debug
# ----------------------------
print("\nLoaded successfully\n")

print("Open:", open_inv.shape)
print("Payments:", payments.shape)
print("Clearance:", clearance.shape)

print("\nOpen columns:")
print(open_inv.columns.tolist())