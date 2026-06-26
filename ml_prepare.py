import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# -----------------------------
# KEEP IMPORTANT COLUMNS
# -----------------------------
cols = [
    "customer_open",
    "amount_open",
    "payment_days",
    "overdue_days",
    "aging_bucket",
    "risk_label",
    "posting_date",
]

df = df[cols].copy()

# -----------------------------
# DATE FEATURES
# -----------------------------
df["posting_date"] = pd.to_datetime(
    df["posting_date"]
)

df["posting_month"] = (
    df["posting_date"].dt.month
)

df["posting_year"] = (
    df["posting_date"].dt.year
)

df.drop(columns=["posting_date"], inplace=True)

# -----------------------------
# HANDLE MISSING
# -----------------------------
df["payment_days"] = (
    df["payment_days"]
    .fillna(0)
)

df["overdue_days"] = (
    df["overdue_days"]
    .fillna(0)
)

# -----------------------------
# ENCODE CATEGORICAL
# -----------------------------
cat_cols = [
    "customer_open",
    "aging_bucket",
]

encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(
        df[col].astype(str)
    )
    encoders[col] = le

# -----------------------------
# TARGET
# -----------------------------
target_encoder = LabelEncoder()

df["risk_label"] = (
    target_encoder.fit_transform(
        df["risk_label"]
    )
)

# -----------------------------
# SPLIT X / y
# -----------------------------
X = df.drop(
    columns=["risk_label"]
)

y = df["risk_label"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)

print(
    "\nTarget mapping:"
)

print(
    dict(
        zip(
            target_encoder.classes_,
            target_encoder.transform(
                target_encoder.classes_
            ),
        )
    )
)