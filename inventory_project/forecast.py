"""
forecast.py
------------
Shared inference module for the Store Inventory Demand Predictor.

Both the Flet desktop app (warehouse_app.py) and the Streamlit web app
(executive_dashboard.py) import functions from this file, so the
prediction logic lives in exactly one place.
"""

import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

MODEL_PATH = "model.pkl"
ENCODERS_PATH = "encoders.pkl"
FEATURE_COLS_PATH = "feature_cols.pkl"
PRODUCTS_PATH = "products.pkl"
SNAPSHOT_PATH = "latest_snapshot.csv"

REORDER_SAFETY_DAYS = 3  # if predicted demand for next N days > current stock -> alert


def load_artifacts():
    """Load model, encoders, feature columns, and product lookup table."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    with open(FEATURE_COLS_PATH, "rb") as f:
        feature_cols = pickle.load(f)
    with open(PRODUCTS_PATH, "rb") as f:
        products = pickle.load(f)
    snapshot = pd.read_csv(SNAPSHOT_PATH, parse_dates=["date"])
    return model, encoders, feature_cols, products, snapshot


def get_product_list(products_df):
    """Return list of (product_id, product_name) tuples for dropdowns."""
    return list(zip(products_df["product_id"], products_df["product_name"]))


def predict_next_day_demand(
    model, encoders, feature_cols, snapshot_row, target_date=None, is_promo=0
):
    """
    Predict demand for a single product on a target date, using the
    product's latest known snapshot (stock, lag features) as the base.

    snapshot_row: a single-row pandas Series from latest_snapshot.csv
                  for the chosen product.
    target_date: datetime object (defaults to the day after the snapshot's date)
    is_promo: 0 or 1, whether a promotion is running on target_date
    """
    if target_date is None:
        target_date = snapshot_row["date"] + timedelta(days=1)

    product_id_enc = encoders["product"].transform([snapshot_row["product_id"]])[0]
    category_enc = encoders["category"].transform([snapshot_row["category"]])[0]

    day_of_week = target_date.weekday()
    month = target_date.month
    day_of_month = target_date.day
    day_of_year = target_date.timetuple().tm_yday
    is_weekend = 1 if day_of_week >= 5 else 0

    row = {
        "product_id_enc": product_id_enc,
        "category_enc": category_enc,
        "day_of_week": day_of_week,
        "month": month,
        "day_of_month": day_of_month,
        "day_of_year": day_of_year,
        "is_weekend": is_weekend,
        "is_promo": is_promo,
        "current_stock": snapshot_row["current_stock"],
        "lag_1": snapshot_row["units_sold"],
        "lag_7": snapshot_row["lag_7"] if "lag_7" in snapshot_row else snapshot_row["units_sold"],
        "rolling_mean_7": snapshot_row["rolling_mean_7"],
    }

    X = pd.DataFrame([row])[feature_cols]
    prediction = model.predict(X)[0]
    return max(0, round(prediction, 1))


def forecast_horizon(model, encoders, feature_cols, snapshot_row, days=7, is_promo=0):
    """
    Forecast demand for the next `days` days for one product.
    Uses a simple rolling approach: each day's prediction feeds into
    the next day's lag_1, approximating a multi-step forecast.
    Returns a DataFrame with columns: date, predicted_demand
    """
    results = []
    current = snapshot_row.copy()
    base_date = current["date"]

    for i in range(1, days + 1):
        target_date = base_date + timedelta(days=i)
        pred = predict_next_day_demand(
            model, encoders, feature_cols, current, target_date, is_promo
        )
        results.append({"date": target_date.strftime("%Y-%m-%d"), "predicted_demand": pred})

        # roll forward: update lag_1 and rolling_mean_7 approximation
        current["lag_7"] = current["lag_1"]
        current["lag_1"] = pred
        current["rolling_mean_7"] = (current["rolling_mean_7"] * 6 + pred) / 7

    return pd.DataFrame(results)


def check_reorder_alert(current_stock, forecast_df, safety_days=REORDER_SAFETY_DAYS):
    """
    Returns (needs_reorder: bool, projected_demand: float, message: str)
    based on whether predicted cumulative demand over `safety_days`
    exceeds current stock.
    """
    projected_demand = forecast_df["predicted_demand"].head(safety_days).sum()
    needs_reorder = projected_demand > current_stock

    if needs_reorder:
        message = (
            f"⚠️ REORDER NEEDED: projected demand for next {safety_days} days "
            f"({projected_demand:.0f} units) exceeds current stock ({current_stock:.0f} units)."
        )
    else:
        message = (
            f"✅ Stock sufficient: current stock ({current_stock:.0f}) covers "
            f"projected {safety_days}-day demand ({projected_demand:.0f} units)."
        )
    return needs_reorder, projected_demand, message


def predict_from_uploaded_csv(model, encoders, feature_cols, uploaded_df):
    """
    Given a user-uploaded CSV (with the same schema as sales_data.csv),
    compute lag/rolling features per product and predict demand for the
    last available date + 1 per product. Handles missing/malformed data
    gracefully by skipping invalid rows instead of crashing.
    """
    df = uploaded_df.copy()
    required_cols = {"date", "product_id", "product_name", "category",
                      "current_stock", "units_sold"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Uploaded file is missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    df = df.sort_values(["product_id", "date"])
    df["lag_1"] = df.groupby("product_id")["units_sold"].shift(1)
    df["lag_7"] = df.groupby("product_id")["units_sold"].shift(7)
    df["rolling_mean_7"] = (
        df.groupby("product_id")["units_sold"].shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    )
    df = df.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"])

    latest_per_product = df.groupby("product_id").tail(1).reset_index(drop=True)

    predictions = []
    for _, row in latest_per_product.iterrows():
        try:
            pred = predict_next_day_demand(model, encoders, feature_cols, row)
            predictions.append({
                "product_id": row["product_id"],
                "product_name": row["product_name"],
                "predicted_demand_tomorrow": pred,
                "current_stock": row["current_stock"],
            })
        except Exception:
            # Unknown product (not seen during training) -> skip gracefully
            continue

    return pd.DataFrame(predictions)
