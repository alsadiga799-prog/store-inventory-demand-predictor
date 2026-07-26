# 📦 Store Inventory Demand Predictor

A machine learning project that forecasts product demand for a retail store
based on historical sales data, and flags products that need to be reordered.

Built for: **AI for App & Web Development — Final Project** (Encrypt-Core Scholarship Program)

---

## What it does

- Trains a **Random Forest Regressor** on historical sales data (with seasonality,
  weekday/weekend effects, promotions, and trend) to predict how many units of
  each product will sell.
- Provides **two interfaces** on top of the same trained model:
  - **`executive_dashboard.py`** — a **Streamlit web app** for executives: overview
    dashboard, per-product forecast charts, and CSV upload for instant predictions.
  - **`warehouse_app.py`** — a **Flet desktop app** for warehouse managers: forecast
    a product's demand, get reorder alerts, and upload a sales CSV for batch predictions.
- Both apps import their prediction logic from a single shared file, **`forecast.py`**,
  so there's no duplicated code between them.

---

## File structure

```
inventory_project/
├── generate_data.py          # Generates synthetic sales_data.csv (2 years, 8 products)
├── train_model.py            # Trains the Random Forest model, saves model.pkl + helpers
├── forecast.py                # SHARED inference logic used by both apps
├── executive_dashboard.py     # Streamlit web app (executives)
├── warehouse_app.py            # Flet desktop app (warehouse managers)
├── requirements.txt
├── sales_data.csv              # generated after running generate_data.py
├── model.pkl                   # generated after running train_model.py
├── encoders.pkl                 # generated after running train_model.py
├── feature_cols.pkl             # generated after running train_model.py
├── products.pkl                  # generated after running train_model.py
└── latest_snapshot.csv           # generated after running train_model.py
```

---

## Setup & Run

Works with a normal Python install **or** inside an Anaconda environment — the
steps are identical either way.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

(If using Anaconda: activate your environment first, e.g. `conda activate myenv`,
then run the same `pip install -r requirements.txt` — these packages aren't
conda-native, so pip is the right tool even inside a conda env.)

### 2. Generate the dataset

```bash
python generate_data.py
```

This creates `sales_data.csv` with 2 years of daily sales for 8 products.

### 3. Train the model

```bash
python train_model.py
```

This prints model performance (MAE, RMSE, R²) and saves `model.pkl`,
`encoders.pkl`, `feature_cols.pkl`, `products.pkl`, and `latest_snapshot.csv`.

Expected performance: **R² ≈ 0.90** (very good fit).

### 4. Run the Streamlit web app (executives)

```bash
streamlit run executive_dashboard.py
```

Opens automatically at `http://localhost:8501`.

### 5. Run the Flet desktop app (warehouse managers)

```bash
python warehouse_app.py
```

Opens as a native desktop window.

---

## CSV upload format

Both apps let you upload a new sales CSV for instant predictions. It must
contain these columns:

```
date, product_id, product_name, category, current_stock, units_sold
```

(Optional columns `day_of_week`, `month`, `is_weekend`, `is_promo` are
recalculated automatically if missing.) At least 7 rows of history per
product are needed to compute the rolling/lag features.

---

## Notes for the demo video

Good things to show and explain:
1. Run `generate_data.py` and `train_model.py`, show the printed R²/MAE/RMSE.
2. Open the Streamlit dashboard — walk through Overview, Product Forecast,
   and CSV upload tabs.
3. Open the Flet desktop app — run a forecast for a product, show the
   reorder alert, then upload a CSV for batch predictions.
4. Mention that `forecast.py` is shared between both apps (no duplicated logic).
