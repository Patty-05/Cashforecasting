import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from catboost import CatBoostClassifier

# -----------------------
# LOAD
# -----------------------
df = pd.read_excel(
    "output/late_payment_dataset.xlsx"
)

# -----------------------
# FEATURES
# -----------------------
features = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Document Type",
    "Posting Key",
    "Amount",
    "Currency"
]

target = "late_payment"

df = df[features + [target]]

# -----------------------
# CLEAN
# -----------------------
for col in features:
    if df[col].dtype == "object":
        df[col] = (
            df[col]
            .astype(str)
            .fillna("Unknown")
        )

df["Amount"] = pd.to_numeric(
    df["Amount"],
    errors="coerce"
).fillna(0)


# -----------------------
# SPLIT
# -----------------------
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

# -----------------------
# CATEGORICAL COLS
# -----------------------
cat_cols = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Document Type",
    "Posting Key",
    "Currency"
]

# -----------------------
# MODEL
# -----------------------
model = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.08,
    eval_metric="AUC",
    random_state=42,
    verbose=100
)

# -----------------------
# TRAIN
# -----------------------
model.fit(
    X_train,
    y_train,
    cat_features=cat_cols
)

# -----------------------
# PREDICT
# -----------------------
pred = model.predict(X_test)

prob = model.predict_proba(
    X_test
)[:,1]
results=X_test.copy()
results["actual"]=y_test.values
results["prediction"]=pred
results["late_probability"]=prob

# -----------------------
# RESULTS
# -----------------------
print("\nConfusion Matrix")
print(
    confusion_matrix(
        y_test,
        pred
    )
)

print("\nClassification Report")
print(
    classification_report(
        y_test,
        pred
    )
)

print("\nROC AUC")
print(
    roc_auc_score(
        y_test,
        prob
    )
)

def risk_band(p):
    if p<0.30:
        return "Low"
    elif p<0.70:
        return "Medium"
    else:
        return "High"
results["risk_category"]=(results["late_probability"].apply(risk_band))
# -----------------------
# IMPORTANCE
# -----------------------
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.get_feature_importance()
})

importance = (
    importance
    .sort_values(
        "Importance",
        ascending=False
    )
)

results.to_excel("output/risk_predictions.xlsx",index=False)
print("\nSaved risk_predictions.xlsx")
print("\nRisk Distribution")

print(
    results["risk_category"]
    .value_counts()
)

print(
    "\nPercentage"
)

print(
    results["risk_category"]
    .value_counts(normalize=True)
    * 100
)
print("\nFeature Importance")
print(importance)