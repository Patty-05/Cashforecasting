import pandas as pd

df = pd.read_excel(
    "output/late_payment_dataset.xlsx"
)

print("\nDays To Clear")

print(
    df["days_to_clear"]
    .describe()
)

print("\nDays 1")

print(
    df["Days 1"]
    .describe()
)

print("\nTop Payment Terms")

print(
    df["Days 1"]
    .value_counts()
    .head(20)
)

print("\nTop Document Types")

print(
    df["Document Type"]
    .value_counts()
)