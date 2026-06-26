import pandas as pd
import os
os.makedirs("models",exist_ok=True)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from catboost import CatBoostRegressor

# ------------------
# LOAD
# ------------------
df = pd.read_excel(
    "output/payment_regression_dataset.xlsx"
)
# =====================================
# CUSTOMER HISTORICAL FEATURES
# =====================================

# Create late payment flag first
df["late_payment"] = (
    df["days_to_clear"] > df["Days 1"]
).astype(int)

# Customer-level statistics
customer_features = (
    df.groupby("Customer")
      .agg(
          cust_avg_days=("days_to_clear", "mean"),
          cust_median_days=("days_to_clear", "median"),
          cust_total_invoices=("days_to_clear", "count"),
          cust_avg_amount=("Amount", "mean"),
          cust_late_rate=("late_payment", "mean")
      )
      .reset_index()
)

# Merge back
df = df.merge(
    customer_features,
    on="Customer",
    how="left"
)

features = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Posting Key",
    "Document Type",
    "Amount",
    "Days 1",
    "Currency",
    "cust_avg_days",
    "cust_median_days",
    "cust_total_invoices",
    "cust_avg_amount",
    "cust_late_rate"
]
target="days_to_clear"
print(df.columns.tolist())
df = df[features + [target]]


print("\nCustomer Features Created")
print(customer_features.head())

# ------------------
# CLEAN
# ------------------
for col in [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Posting Key",
    "Document Type",
    "Currency"
]:
    df[col] = (
        df[col]
        .astype(str)
        .fillna("Unknown")
    )

df["Amount"] = pd.to_numeric(
    df["Amount"],
    errors="coerce"
).fillna(0)

df["Days 1"] = pd.to_numeric(
    df["Days 1"],
    errors="coerce"
).fillna(0)

for col in [
    "cust_avg_days",
    "cust_median_days",
    "cust_total_invoices",
    "cust_avg_amount",
    "cust_late_rate"
]:
    df[col]=pd.to_numeric(df[col],errors="coerce").fillna(0)

# ------------------
# SPLIT
# ------------------
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

# ------------------
# MODEL
# ------------------
model = CatBoostRegressor(
    iterations=300,
    depth=6,
    learning_rate=0.08,
    random_state=42,
    verbose=100
)

cat_cols = [
    "Customer",
    "Fiscal Year",
    "Posting period",
    "Posting Key",
    "Document Type",
    "Currency"
]

model.fit(
    X_train,
    y_train,
    cat_features=cat_cols
)

# ------------------
# PREDICT
# ------------------
pred = model.predict(X_test)

# ------------------
# METRICS
# ------------------
mae = mean_absolute_error(
    y_test,
    pred
)

rmse = mean_squared_error(
    y_test,
    pred
) ** 0.5

r2 = r2_score(
    y_test,
    pred
)
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.get_feature_importance()
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)
print("\nMAE:", mae)
print("RMSE:", rmse)
print("R2:", r2) 

model.save_model("models/payment_date_catboost.cbm")
print("\nModel saved successfully")