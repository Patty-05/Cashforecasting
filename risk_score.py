import pandas as pd

master = pd.read_excel(
    "output/master_table.xlsx"
)

# normalize amount
master["amount_score"] = (
    master["amount_open"]
    /
    master["amount_open"].max()
)

# normalize overdue
overdue_positive = (
    master["overdue_days"]
    .clip(lower=0)
)

master["overdue_score"] = (
    overdue_positive
    /
    overdue_positive.max()
)

# weighted score
master["risk_score"] = (
    0.6 * master["overdue_score"]
    +
    0.4 * master["amount_score"]
)

# labels
def label(x):
    if x < 0.3:
        return "Low"
    elif x < 0.6:
        return "Medium"
    else:
        return "High"

master["risk_label"] = (
    master["risk_score"]
    .apply(label)
)

print(
    master[
        [
            "customer_open",
            "document_number",
            "amount_open",
            "overdue_days",
            "risk_score",
            "risk_label"
        ]
    ]
    .sort_values(
        by="risk_score",
        ascending=False
    )
    .head(20)
)

master.to_excel(
    "output/final_master.xlsx",
    index=False
)