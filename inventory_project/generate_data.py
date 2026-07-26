"""
Generates a realistic synthetic retail sales dataset for the
Store Inventory Demand Predictor project.

Produces: sales_data.csv with columns:
    date, product_id, product_name, category, day_of_week, month,
    is_weekend, is_promo, current_stock, units_sold
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

PRODUCTS = [
    {"product_id": "P001", "product_name": "Basmati Rice 5kg", "category": "Grains", "base_demand": 40},
    {"product_id": "P002", "product_name": "Sunflower Oil 1L", "category": "Oils", "base_demand": 55},
    {"product_id": "P003", "product_name": "Fresh Milk 1L", "category": "Dairy", "base_demand": 90},
    {"product_id": "P004", "product_name": "White Bread", "category": "Bakery", "base_demand": 70},
    {"product_id": "P005", "product_name": "Chicken Breast 1kg", "category": "Meat", "base_demand": 35},
    {"product_id": "P006", "product_name": "Bottled Water 1.5L", "category": "Beverages", "base_demand": 100},
    {"product_id": "P007", "product_name": "Laundry Detergent 3kg", "category": "Household", "base_demand": 20},
    {"product_id": "P008", "product_name": "Instant Noodles Pack", "category": "Snacks", "base_demand": 60},
]

START_DATE = datetime(2024, 1, 1)
N_DAYS = 365 * 2  # two years of daily history

rows = []
for product in PRODUCTS:
    base = product["base_demand"]
    # a slight upward trend per product, plus product-specific weekly seasonality strength
    trend_slope = np.random.uniform(0.01, 0.04)
    weekend_boost = np.random.uniform(1.15, 1.4)
    yearly_amp = np.random.uniform(0.1, 0.3)

    stock = base * np.random.uniform(3, 6)  # starting stock

    for day_idx in range(N_DAYS):
        current_date = START_DATE + timedelta(days=day_idx)
        day_of_week = current_date.weekday()  # 0=Monday
        month = current_date.month
        is_weekend = 1 if day_of_week >= 5 else 0

        # promotions happen randomly ~8% of days
        is_promo = 1 if np.random.rand() < 0.08 else 0

        # seasonal effect (yearly cycle, peak in winter months for groceries e.g.)
        seasonal_factor = 1 + yearly_amp * np.sin(2 * np.pi * (month / 12))

        # trend growth over time
        trend_factor = 1 + trend_slope * (day_idx / 365)

        demand = base * seasonal_factor * trend_factor
        if is_weekend:
            demand *= weekend_boost
        if is_promo:
            demand *= np.random.uniform(1.3, 1.8)

        # add random noise
        demand = max(0, np.random.normal(demand, demand * 0.12))
        units_sold = int(round(demand))

        # update stock: previous stock - sold + occasional restock
        stock = max(0, stock - units_sold)
        if stock < base * 1.5:
            restock_amount = base * np.random.uniform(4, 7)
            stock += restock_amount

        rows.append({
            "date": current_date.strftime("%Y-%m-%d"),
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "category": product["category"],
            "day_of_week": day_of_week,
            "month": month,
            "is_weekend": is_weekend,
            "is_promo": is_promo,
            "current_stock": round(stock, 0),
            "units_sold": units_sold,
        })

df = pd.DataFrame(rows)
df.to_csv("sales_data.csv", index=False)
print(f"Generated {len(df)} rows across {len(PRODUCTS)} products.")
print(df.head())
