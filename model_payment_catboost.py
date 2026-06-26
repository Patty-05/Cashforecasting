import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from catboost import (
    CatBoostRegressor
)

# -----------------------
# LOAD
# -----------------------
df = pd.read_excel(
    "output/payment_model_base.xlsx"
)

# -----------------------
# CLEAN
# -----------------------
df["customer_open"] = (
    df["customer_open"]
    .fillna("unknown")
    .astype(str)
)

num_cols = [
    "amount_open",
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

# -----------------------
# FEATURES
# -----------------------
X = df.drop(
    columns=["days_to_pay"]
)

y = df["days_to_pay"]

# -----------------------
# SPLIT
# -----------------------
X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )
)

# -----------------------
# MODEL
# -----------------------
model = CatBoostRegressor(
    iterations=300,
    learning_rate=0.08,
    depth=6,
    random_state=42,
    verbose=False,
)

# -----------------------
# TRAIN
# -----------------------
model.fit(
    X_train,
    y_train,
    cat_features=["customer_open"]
)

# -----------------------
# PREDICT
# -----------------------
pred = model.predict(
    X_test
)

# -----------------------
# METRICS
# -----------------------
print("\nMAE:")
print(
    mean_absolute_error(
        y_test,
        pred
    )
)

print("\nRMSE:")
print(
    mean_squared_error(
        y_test,
        pred
    ) ** 0.5
)

print("\nR2:")
print(
    r2_score(
        y_test,
        pred
    )
)

# -----------------------
# SAVE
# -----------------------
out = X_test.copy()

out["actual_days"] = y_test.values
out["predicted_days"] = pred

out.to_excel(
    "output/payment_predictions.xlsx",
    index=False
)

print(
    "\nSaved payment_predictions.xlsx"
)