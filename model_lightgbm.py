import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from lightgbm import LGBMClassifier

# ----------------------------
# LOAD
# ----------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# ----------------------------
# OPTIONAL
# ----------------------------
optional_cols = [
    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",
]

for col in optional_cols:
    if col not in df.columns:
        df[col] = 0

# ----------------------------
# FEATURES
# ----------------------------
cols = [
    "customer_open",
    "amount_open",
    "payment_days",

    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",

    "risk_label",
]

df = df[cols].copy()

# ----------------------------
# CLEAN
# ----------------------------
df["customer_open"] = (
    df["customer_open"]
    .fillna("unknown")
    .astype(str)
)

cust_encoder = LabelEncoder()

df["customer_open"] = (
    cust_encoder.fit_transform(
        df["customer_open"]
    )
)

target_encoder = LabelEncoder()

df["risk_label"] = (
    target_encoder.fit_transform(
        df["risk_label"]
    )
)

num_cols = [
    "amount_open",
    "payment_days",
    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",
]

for col in num_cols:
    df[col] = (
        pd.to_numeric(
            df[col],
            errors="coerce"
        )
        .fillna(0)
    )

# ----------------------------
# SPLIT
# ----------------------------
X = df.drop(
    columns=["risk_label"]
)

y = df["risk_label"]

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
)

# ----------------------------
# MODEL
# ----------------------------
model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.08,
    random_state=42,
)

# ----------------------------
# TRAIN
# ----------------------------
model.fit(
    X_train,
    y_train
)

# ----------------------------
# PREDICT
# ----------------------------
pred = model.predict(
    X_test
)

# ----------------------------
# RESULTS
# ----------------------------
print("\nAccuracy:")
print(
    accuracy_score(
        y_test,
        pred
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        pred
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        pred
    )
)

# ----------------------------
# FEATURE IMPORTANCE
# ----------------------------
importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = (
    importance
    .sort_values(
        "importance",
        ascending=False
    )
)

print("\nFeature Importance:")
print(importance)

print(
    "\nSaved LightGBM run"
)