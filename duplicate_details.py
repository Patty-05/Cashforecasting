import pandas as pd

master = pd.read_excel(
    "output/master_table.xlsx"
)

dupes = master[
    master.duplicated(
        subset=[
            "company_code",
            "document_number",
            "item"
        ],
        keep=False
    )
]

print("Duplicate rows:")
print(dupes.shape)

print(
    dupes[
        [
            "company_code",
            "document_number",
            "item",
            "customer_open",
            "amount_open"
        ]
    ]
    .head(25)
)