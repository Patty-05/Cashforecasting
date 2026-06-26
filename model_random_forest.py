import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ----------------------------------------
# LOAD MASTER TABLE
# ----------------------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# ----------------------------------------
# KEEP ONLY SAFE FEATURES
# (known when invoice is created)
# ----------------------------------------
cols = [
    "customer_open",
    "amount_open",
    "payment_days",
    "posting_date",
    "risk_label",
]

df = df[cols].copy()

# ----------------------------------------
# CLEAN NULLS
# ----------------------------------------
df["customer_open"] = (
    df["customer_open"]
    .fillna("unknown")
    .astype(str)
)

df["amount_open"] = (
    df["amount_open"]
    .fillna(0)
)

df["payment_days"] = (
    df["payment_days"]
    .fillna(0)
)

df["risk_label"] = (
    df["risk_label"]
    .fillna("Low")
)

# ----------------------------------------
# DATE FEATURES
# ----------------------------------------
df["posting_date"] = pd.to_datetime(
    df["posting_date"],
    errors="coerce"
)

df["posting_month"] = (
    df["posting_date"]
    .dt.month
    .fillna(0)
    .astype(int)
)

df["posting_year"] = (
    df["posting_date"]
    .dt.year
    .fillna(0)
    .astype(int)
)

df.drop(
    columns=["posting_date"],
    inplace=True
)

# ----------------------------------------
# ENCODE CUSTOMER
# ----------------------------------------
customer_encoder = LabelEncoder()

df["customer_open"] = (
    customer_encoder.fit_transform(
        df["customer_open"]
    )
)

# ----------------------------------------
# ENCODE TARGET
# ----------------------------------------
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

# ----------------------------------------
# SPLIT
# ----------------------------------------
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

# ----------------------------------------
# RANDOM FOREST
# ----------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

# ----------------------------------------
# TRAIN
# ----------------------------------------
model.fit(
    X_train,
    y_train
)

# ----------------------------------------
# PREDICT
# ----------------------------------------
pred = model.predict(
    X_test
)

# ----------------------------------------
# METRICS
# ----------------------------------------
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

# ----------------------------------------
# FEATURE IMPORTANCE
# ----------------------------------------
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

# ----------------------------------------
# SAVE PREDICTIONS
# ----------------------------------------
results = X_test.copy()

results["actual"] = y_test.values
results["predicted"] = pred

results.to_excel(
    "output/random_forest_predictions.xlsx",
    index=False
)

print(
    "\n✅ Saved: output/random_forest_predictions.xlsx"
)