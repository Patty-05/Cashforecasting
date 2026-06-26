import pandas as pd
combined_output = r"data/combined_output.XLSX"
df = pd.read_excel(combined_output)

df["Posting Date"] = pd.to_datetime(
    df["Posting Date"]
)

df["Clearing date"] = pd.to_datetime(
    df["Clearing date"]
)

df["days_to_clear"] = (
    df["Clearing date"]
    -
    df["Posting Date"]
).dt.days

print(df["days_to_clear"].describe())