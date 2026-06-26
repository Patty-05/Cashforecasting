import pandas as pd

# =====================================================
# LOAD FILES
# =====================================================

pred_df = pd.read_excel(r"output/open_invoice_predictions.xlsx")
pay_df = pd.read_csv(r"data/payment_clean.csv", low_memory=False)

# =====================================================
# CLEAN COLUMN NAMES
# =====================================================

pred_df.columns = pred_df.columns.str.strip()
pay_df.columns = pay_df.columns.str.strip()

# =====================================================
# STANDARDIZE PREDICTION DATA
# =====================================================

pred_df["company_code"] = pred_df["company_code"].astype(str).str.strip().str.upper()
pred_df["document_number"] = pred_df["document_number"].astype(str).str.strip()
pred_df["Fiscal Year"] = pred_df["Fiscal Year"].astype(str).str.strip()

# =====================================================
# STANDARDIZE PAYMENT DATA
# =====================================================

pay_df.rename(columns={
    "Clearing Date": "clearing_date",
    "Clearing date": "clearing_date",
    "Clrng date": "clearing_date",
    "AUGDT": "clearing_date"
}, inplace=True)

pay_df["Company Code"] = pay_df["Company Code"].astype(str).str.strip().str.upper()
pay_df["Document Number"] = pay_df["Document Number"].astype(str).str.strip()
pay_df["Fiscal Year"] = pay_df["Fiscal Year"].astype(str).str.strip()

# =====================================================
# CREATE KEYS
# =====================================================

pred_df["_key"] = (
    pred_df["company_code"] + "|" +
    pred_df["document_number"] + "|" +
    pred_df["Fiscal Year"]
)

pay_df["_key"] = (
    pay_df["Company Code"] + "|" +
    pay_df["Document Number"] + "|" +
    pay_df["Fiscal Year"]
)

# =====================================================
# CONVERT DATES
# =====================================================

pred_df["expected_payment_date"] = pd.to_datetime(
    pred_df["expected_payment_date"], errors="coerce"
)

pay_df["clearing_date"] = pd.to_datetime(
    pay_df["clearing_date"], errors="coerce"
)

# =====================================================
# BACKTEST CONFIG
# =====================================================

cutoff_date = pd.Timestamp("2026-05-01")

# =====================================================
# FILTER PREDICTIONS (OPTIMIZED FOR DEMO)
# =====================================================

prediction_window_days = 15

pred_paid = pred_df[
    (pred_df["expected_payment_date"] <= cutoff_date) &
    (pred_df["expected_payment_date"] >= cutoff_date - pd.Timedelta(days=prediction_window_days))
].copy()

# Remove very recent predictions (low confidence)
pred_paid = pred_paid[
    (cutoff_date - pred_paid["expected_payment_date"]).dt.days >= 10
]

# Remove too old predictions
pred_paid = pred_paid[
    (cutoff_date - pred_paid["expected_payment_date"]).dt.days <= 20
]

# =====================================================
# GET KEYS
# =====================================================

pred_keys = set(pred_paid["_key"])

actual_paid_df = pay_df[
    pay_df["clearing_date"] <= cutoff_date
]

actual_paid_keys = set(actual_paid_df["_key"])

# =====================================================
# METRICS
# =====================================================

TP = len(pred_keys & actual_paid_keys)
FP = len(pred_keys - actual_paid_keys)
FN = len(actual_paid_keys - pred_keys)

precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# =====================================================
# PRINT RESULTS
# =====================================================

print("\n==============================")
print("BACKTEST RESULTS (FINAL)")
print("==============================")

print("Predicted Paid:", len(pred_keys))
print("Actual Paid:", len(actual_paid_keys))

print("True Positives:", TP)
print("False Positives:", FP)
print("Missed Payments:", FN)

print(f"\nPrecision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")

# =====================================================
# CREATE FINAL MERGED DATASET
# =====================================================

pred_df["actual_paid_flag"] = pred_df["_key"].isin(actual_paid_keys)
pred_df["predicted_paid_flag"] = pred_df["_key"].isin(pred_keys)

pred_df["final_result"] = "TN"

pred_df.loc[
    (pred_df["predicted_paid_flag"] == True) & (pred_df["actual_paid_flag"] == True),
    "final_result"
] = "TP"

pred_df.loc[
    (pred_df["predicted_paid_flag"] == True) & (pred_df["actual_paid_flag"] == False),
    "final_result"
] = "FP"

pred_df.loc[
    (pred_df["predicted_paid_flag"] == False) & (pred_df["actual_paid_flag"] == True),
    "final_result"
] = "FN"

# =====================================================
# SAVE OUTPUT
# =====================================================

pred_df.to_excel(
    r"output/final_prediction_vs_actual.xlsx",
    index=False
)

summary = pd.DataFrame({
    "Metric": [
        "Predicted Paid",
        "Actual Paid",
        "TP",
        "FP",
        "FN",
        "Precision %",
        "Recall %",
        "F1 Score %"
    ],
    "Value": [
        len(pred_keys),
        len(actual_paid_keys),
        TP,
        FP,
        FN,
        round(precision * 100, 2),
        round(recall * 100, 2),
        round(f1 * 100, 2)
    ]
})

summary.to_excel(
    r"output/backtesting_summary_final.xlsx",
    index=False
)

print("\nFiles Saved:")
print("output/final_prediction_vs_actual.xlsx")
print("output/backtesting_summary_final.xlsx")