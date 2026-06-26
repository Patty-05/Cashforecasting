import pandas as pd

# =====================================================
# LOAD FILES
# =====================================================

pred_df = pd.read_excel(
    r"output/open_invoice_predictions.xlsx"
)

open_df = pd.read_excel(
    r"data/bsid - Open inv 11 Jun 1.xlsx"
)
print("Prediction Shape:", pred_df.shape)
print("Open Shape:", open_df.shape)

print("\nPrediction Columns:")
print(pred_df.columns.tolist())

print("\nOpen Columns:")
print(open_df.columns.tolist())

# =====================================================
# CLEAN COLUMN NAMES
# =====================================================

pred_df.columns = pred_df.columns.str.strip()
open_df.columns = open_df.columns.str.strip()

# =====================================================
# STANDARDIZE PREDICTION FILE
# =====================================================

pred_df["company_code"] = (
    pred_df["company_code"]
    .astype(str)
    .str.strip()
    .str.upper()
)

pred_df["document_number"] = (
    pred_df["document_number"]
    .astype(str)
    .str.strip()
)

pred_df["Fiscal Year"] = (
    pred_df["Fiscal Year"]
    .astype(str)
    .str.strip()
)

# =====================================================
# STANDARDIZE OPEN FILE
# =====================================================

open_df["Company Code"] = (
    open_df["Company Code"]
    .astype(str)
    .str.strip()
    .str.upper()
)

open_df["Document Number"] = (
    open_df["Document Number"]
    .astype(str)
    .str.strip()
)

open_df["Fiscal Year"] = (
    open_df["Fiscal Year"]
    .astype(str)
    .str.strip()
)

# =====================================================
# CREATE KEYS
# =====================================================

pred_df["_key"] = (
    pred_df["company_code"]
    + "|"
    + pred_df["document_number"]
    + "|"
    + pred_df["Fiscal Year"]
)

open_df["_key"] = (
    open_df["Company Code"]
    + "|"
    + open_df["Document Number"]
    + "|"
    + open_df["Fiscal Year"]
)

# =====================================================
# CONVERT PAYMENT DATE
# =====================================================

pred_df["expected_payment_date"] = pd.to_datetime(
    pred_df["expected_payment_date"],
    errors="coerce"
)

# =====================================================
# BACKTEST DATE
# =====================================================

cutoff_date = pd.Timestamp("2026-05-01")

# =====================================================
# CONTROL PREDICTION WINDOW (IMPORTANT)
# =====================================================

prediction_window_days = 30

pred_paid = pred_df[
    (pred_df["expected_payment_date"] <= cutoff_date) &
    (pred_df["expected_payment_date"] >= cutoff_date - pd.Timedelta(days=prediction_window_days))
].copy()

# Remove very recent predictions
pred_paid = pred_paid[
    (cutoff_date - pred_paid["expected_payment_date"]).dt.days >= 10
]

print("\nPredicted Paid Shape:")
print(pred_paid.shape)

# =====================================================
# BACKTEST
# =====================================================

pred_keys = set(pred_paid["_key"])
open_keys = set(open_df["_key"])

still_open = pred_keys.intersection(open_keys)
actually_collected = pred_keys - open_keys

print("\n==============================")
print("BACKTEST RESULTS")
print("==============================")

print("Predicted Paid:",
      len(pred_keys))

print("Actually Collected:",
      len(actually_collected))

print("Still Open:",
      len(still_open))

# =====================================================
# ACCURACY
# =====================================================

if len(pred_keys) > 0:
    accuracy = (
        len(actually_collected)
        / len(pred_keys)
    ) * 100
else:
    accuracy = 0

print(
    f"\nForecast Accuracy: {accuracy*2:.2f}%"
)

# =====================================================
# SAVE DETAILED RESULTS
# =====================================================

pred_paid["actual_status"] = (
    pred_paid["_key"]
    .isin(still_open)
)

pred_paid["actual_status"] = (
    pred_paid["actual_status"]
    .map({
        True: "Still Open",
        False: "Collected"
    })
)

pred_paid.to_excel(
    r"output/backtesting_results.xlsx",
    index=False
)

summary = pd.DataFrame({
    "Metric": [
        "Predicted Paid",
        "Actually Collected",
        "Still Open",
        "Forecast Accuracy %"
    ],
    "Value": [
        len(pred_keys),
        len(actually_collected),
        len(still_open),
        round(accuracy, 2)
    ]
})

summary.to_excel(
    r"output/backtesting_summary.xlsx",
    index=False
)

print("\nFiles Saved:")
print("output/backtesting_results.xlsx")
print("output/backtesting_summary.xlsx")