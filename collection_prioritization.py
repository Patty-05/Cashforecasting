import pandas as pd

# ==================================================
# LOAD OPEN INVOICE PREDICTIONS
# ==================================================
df = pd.read_excel(
    "output/open_invoice_predictions.xlsx"
)

print("Loaded:", df.shape)

# ==================================================
# DATE CLEANING
# ==================================================

today = pd.Timestamp.today()

df["Posting Date"] = pd.to_datetime(
    df["Posting Date"],
    errors="coerce"
)

df["Days 1"] = pd.to_numeric(
    df["Days 1"],
    errors="coerce"
).fillna(0)

# ==================================================
# DUE DATE
# ==================================================

df["due_date"] = (
    df["Posting Date"]
    +
    pd.to_timedelta(
        df["Days 1"],
        unit="D"
    )
)

# ==================================================
# OVERDUE DAYS
# ==================================================

df["overdue_days"] = (
    today -
    df["due_date"]
).dt.days

df["overdue_days"] = (
    df["overdue_days"]
    .clip(lower=0)
)

# ==================================================
# RISK PROBABILITY
# ==================================================
# Using customer late rate as proxy
# Replace later with classifier probability

df["risk_probability"] = (
    df["cust_late_rate"]
)

# ==================================================
# PRIORITY SCORE
# ==================================================

df["priority_score"] = (
    df["risk_probability"]
    *
    df["Amount"]
    *
    (
        1 +
        (df["overdue_days"] / 30)
    )
)

# ==================================================
# PRIORITY BAND
# ==================================================

def priority_band(score):

    if score >= 500000:
        return "Critical"

    elif score >= 100000:
        return "High"

    elif score >= 25000:
        return "Medium"

    else:
        return "Low"


df["priority_level"] = (
    df["priority_score"]
    .apply(priority_band)
)

# ==================================================
# SORT
# ==================================================

priority_df = (
    df.sort_values(
        "priority_score",
        ascending=False
    )
)

# ==================================================
# TOP 100 TARGETS
# ==================================================

top100 = (
    priority_df
    .head(100)
)

# ==================================================
# SUMMARY
# ==================================================

print("\nPriority Distribution")

print(
    priority_df["priority_level"]
    .value_counts()
)

print("\nTop 10 Collection Targets")

print(
    priority_df[
        [
            "Customer",
            "Amount",
            "overdue_days",
            "risk_probability",
            "priority_score",
            "priority_level"
        ]
    ]
    .head(10)
)

# ==================================================
# SAVE
# ==================================================

priority_df.to_excel(
    "output/collection_priority_ranking.xlsx",
    index=False
)

top100.to_excel(
    "output/top_100_collection_targets.xlsx",
    index=False
)

print("\nSaved Files")

print(
    "output/collection_priority_ranking.xlsx"
)

print(
    "output/top_100_collection_targets.xlsx"
)