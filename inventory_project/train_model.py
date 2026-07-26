"""
Trains a Random Forest Regressor to forecast product demand
(units_sold) based on historical sales data.

Saves:
    model.pkl        -> trained RandomForestRegressor
    encoders.pkl      -> LabelEncoders for categorical columns
    feature_cols.pkl  -> list of feature column names (order matters)
    products.pkl      -> lookup table of product metadata (id -> name/category/avg demand)
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

df = pd.read_csv("sales_data.csv", parse_dates=["date"])

# --- Feature engineering ---
df["day_of_month"] = df["date"].dt.day
df["day_of_year"] = df["date"].dt.dayofyear

# Lag features: previous day's sales for the same product (helps a lot for demand forecasting)
df = df.sort_values(["product_id", "date"])
df["lag_1"] = df.groupby("product_id")["units_sold"].shift(1)
df["lag_7"] = df.groupby("product_id")["units_sold"].shift(7)
df["rolling_mean_7"] = (
    df.groupby("product_id")["units_sold"]
    .shift(1)
    .rolling(window=7)
    .mean()
    .reset_index(level=0, drop=True)
)

df = df.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"]).reset_index(drop=True)

# Encode product_id and category
le_product = LabelEncoder()
le_category = LabelEncoder()
df["product_id_enc"] = le_product.fit_transform(df["product_id"])
df["category_enc"] = le_category.fit_transform(df["category"])

FEATURE_COLS = [
    "product_id_enc", "category_enc", "day_of_week", "month", "day_of_month",
    "day_of_year", "is_weekend", "is_promo", "current_stock",
    "lag_1", "lag_7", "rolling_mean_7",
]
TARGET_COL = "units_sold"

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("=== Model Performance ===")
print(f"MAE:  {mae:.2f} units")
print(f"RMSE: {rmse:.2f} units")
print(f"R^2:  {r2:.3f}")

# --- Build product lookup table (for the apps to use) ---
product_lookup = (
    df.groupby("product_id")
    .agg(
        product_name=("product_name", "first"),
        category=("category", "first"),
        avg_daily_demand=("units_sold", "mean"),
    )
    .reset_index()
)

# --- Save artifacts ---
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoders.pkl", "wb") as f:
    pickle.dump({"product": le_product, "category": le_category}, f)

with open("feature_cols.pkl", "wb") as f:
    pickle.dump(FEATURE_COLS, f)

with open("products.pkl", "wb") as f:
    pickle.dump(product_lookup, f)

# Save a "latest snapshot" per product (last known lag/rolling values + stock)
# so the apps can forecast the *next* day without needing the user to type lag values.
latest_snapshot = (
    df.sort_values("date")
    .groupby("product_id")
    .tail(1)
    .reset_index(drop=True)
)
latest_snapshot.to_csv("latest_snapshot.csv", index=False)

print("\nSaved model.pkl, encoders.pkl, feature_cols.pkl, products.pkl, latest_snapshot.csv")
