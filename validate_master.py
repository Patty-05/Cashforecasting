import pandas as pd

master = pd.read_excel(
    "output/master_table.xlsx"
)

print(master.shape)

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