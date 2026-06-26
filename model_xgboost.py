import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier

# ---------------------------------------
# LOAD
# ---------------------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# ---------------------------------------
# OPTIONAL FEATURES
# ---------------------------------------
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

# ---------------------------------------
# FEATURES
# no posting month/year
# ---------------------------------------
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

# ---------------------------------------
# CLEAN
# ---------------------------------------
df["customer_open"] = (
    df["customer_open"]
    .fillna("unknown")
    .astype(str)
)

numeric_cols = [
    "amount_open",
    "payment_days",
    "customer_num_invoices",
    "customer_avg_amount",
    "customer_amount_ratio",
    "customer_age_years",
    "historical_risk",
]

for col in numeric_cols:
    df[col] = (
        pd.to_numeric(
            df[col],
            errors="coerce"
        )
        .fillna(0)
    )

df["risk_label"] = (
    df["risk_label"]
    .fillna("Low")
)

# ---------------------------------------
# ENCODE CUSTOMER
# ---------------------------------------
customer_encoder = LabelEncoder()

df["customer_open"] = (
    customer_encoder.fit_transform(
        df["customer_open"]
    )
)

# ---------------------------------------
# ENCODE TARGET
# ---------------------------------------
target_encoder = LabelEncoder()

df["risk_label"] = (
    target_encoder.fit_transform(
        df["risk_label"]
    )
)

print("\nTarget mapping:")
print(
    dict(
        zip(
            target_encoder.classes_,
            target_encoder.transform(
                target_encoder.classes_
            )
        )
    )
)

# ---------------------------------------
# SPLIT
# ---------------------------------------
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

print("\nTrain:", X_train.shape)
print("Test :", X_test.shape)

# ---------------------------------------
# MODEL
# ---------------------------------------
model = XGBClassifier(
    n_estimators=250,
    max_depth=6,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,

    objective="multi:softmax",
    num_class=3,

    random_state=42,
)

# ---------------------------------------
# TRAIN
# ---------------------------------------
model.fit(
    X_train,
    y_train
)

# ---------------------------------------
# PREDICT
# ---------------------------------------
pred = model.predict(
    X_test
)

# ---------------------------------------
# METRICS
# ---------------------------------------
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

# ---------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------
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

# ---------------------------------------
# SAVE
# ---------------------------------------
results = X_test.copy()

results["actual"] = y_test.values
results["predicted"] = pred

results.to_excel(
    "output/xgboost_predictions.xlsx",
    index=False
)

print(
    "\n✅ Saved: output/xgboost_predictions.xlsx"
)