import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from catboost import CatBoostClassifier

# ---------------------------------------
# LOAD DATA
# ---------------------------------------
df = pd.read_excel(
    "output/master_table.xlsx"
)

# ---------------------------------------
# OPTIONAL COLUMNS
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
# TARGET ENCODE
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
# CATEGORICAL COLUMN
# ---------------------------------------
cat_features = [
    X.columns.get_loc("customer_open")
]

# ---------------------------------------
# MODEL
# ---------------------------------------
model = CatBoostClassifier(
    iterations=1000,
    depth=8,
    learning_rate=0.04,

    loss_function="MultiClass",
    class_weights=[1,2,2],
    random_seed=42,
    verbose=False,
)

# ---------------------------------------
# TRAIN
# ---------------------------------------
model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
)

# ---------------------------------------
# PREDICT
# ---------------------------------------
pred = model.predict(X_test)

pred = pred.flatten()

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
    "importance": model.get_feature_importance()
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
    "output/catboost_predictions.xlsx",
    index=False
)

print(
    "\n✅ Saved: output/catboost_predictions.xlsx"
)