import pandas as pd

# -----------------------------
# LOAD MASTER
# -----------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# -----------------------------
# CREATE RISK LABEL
# -----------------------------
def label_risk(x):

    if pd.isna(x):
        return "Low"

    elif x <= 0:
        return "Low"

    elif x <= 30:
        return "Medium"

    else:
        return "High"


df["risk_label"] = (
    df["overdue_days"]
    .apply(label_risk)
)

# -----------------------------
# CHECK COUNTS
# -----------------------------
print(
    df["risk_label"]
    .value_counts()
)

# -----------------------------
# SAVE BACK
# -----------------------------
df.to_excel(
    "output/master_table.xlsx",
    index=False
)

print(
    "\n✅ risk_label created"
)