"""
executive_dashboard.py
------------------------
Streamlit web app for EXECUTIVES.

Run with: streamlit run executive_dashboard.py

Features:
- Overview dashboard of all products
- Per-product demand forecast chart (next 7/14/30 days)
- Upload a new sales CSV and get instant demand predictions
- Reorder alerts summary across all products
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from forecast import (
    load_artifacts,
    get_product_list,
    forecast_horizon,
    check_reorder_alert,
    predict_from_uploaded_csv,
)

st.set_page_config(page_title="Inventory Demand Dashboard", layout="wide")

# ---------- Load model artifacts (cached so it only loads once) ----------
@st.cache_resource
def get_artifacts():
    return load_artifacts()

try:
    model, encoders, feature_cols, products_df, snapshot_df = get_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Please run `train_model.py` first to generate "
        "model.pkl, encoders.pkl, feature_cols.pkl, products.pkl, and latest_snapshot.csv."
    )
    st.stop()

st.title("📦 Store Inventory Demand Dashboard")
st.caption("Executive view — demand forecasting & reorder insights across all products")

tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔮 Product Forecast", "📁 Upload New Sales Data"])

# =========================================================
# TAB 1: OVERVIEW
# =========================================================
with tab1:
    st.subheader("All Products — Reorder Status")

    horizon_days = st.slider("Forecast horizon (days) for reorder check", 3, 30, 7, key="overview_horizon")

    overview_rows = []
    with st.spinner("Computing forecasts for all products..."):
        for _, prod in products_df.iterrows():
            pid = prod["product_id"]
            snap_row = snapshot_df[snapshot_df["product_id"] == pid]
            if snap_row.empty:
                continue
            snap_row = snap_row.iloc[0]

            fc = forecast_horizon(model, encoders, feature_cols, snap_row, days=horizon_days)
            needs_reorder, projected_demand, _ = check_reorder_alert(
                snap_row["current_stock"], fc, safety_days=horizon_days
            )
            overview_rows.append({
                "Product": prod["product_name"],
                "Category": prod["category"],
                "Current Stock": int(snap_row["current_stock"]),
                f"Projected {horizon_days}-Day Demand": round(projected_demand, 1),
                "Status": "⚠️ Reorder Needed" if needs_reorder else "✅ OK",
            })

    overview_df = pd.DataFrame(overview_rows)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Products", len(overview_df))
    col2.metric("Need Reorder", int((overview_df["Status"] == "⚠️ Reorder Needed").sum()))
    col3.metric("Stock OK", int((overview_df["Status"] == "✅ OK").sum()))

    st.dataframe(overview_df, use_container_width=True, hide_index=True)

    # Bar chart of projected demand by product
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(overview_df["Product"], overview_df[f"Projected {horizon_days}-Day Demand"], color="#2563eb")
    ax.set_ylabel("Projected Demand (units)")
    ax.set_title(f"Projected {horizon_days}-Day Demand by Product")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)

# =========================================================
# TAB 2: PRODUCT FORECAST
# =========================================================
with tab2:
    st.subheader("Single Product Demand Forecast")

    product_options = get_product_list(products_df)
    product_labels = [f"{name} ({pid})" for pid, name in product_options]
    selected_label = st.selectbox("Select a product", product_labels)
    selected_pid = product_options[product_labels.index(selected_label)][0]

    days = st.slider("Forecast horizon (days)", 3, 30, 14, key="product_horizon")
    promo = st.checkbox("Assume a promotion is running during this period?")

    snap_row = snapshot_df[snapshot_df["product_id"] == selected_pid].iloc[0]
    with st.spinner("Running forecast..."):
        fc_df = forecast_horizon(model, encoders, feature_cols, snap_row, days=days, is_promo=int(promo))

    needs_reorder, projected_demand, message = check_reorder_alert(
        snap_row["current_stock"], fc_df, safety_days=min(days, 7)
    )

    if needs_reorder:
        st.warning(message)
    else:
        st.success(message)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(fc_df["date"], fc_df["predicted_demand"], marker="o", color="#16a34a")
    ax2.axhline(snap_row["current_stock"], color="red", linestyle="--", label="Current Stock")
    ax2.set_ylabel("Units")
    ax2.set_title(f"Demand Forecast — {selected_label}")
    ax2.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig2)

    st.dataframe(fc_df, use_container_width=True, hide_index=True)

# =========================================================
# TAB 3: UPLOAD NEW SALES DATA
# =========================================================
with tab3:
    st.subheader("Upload Sales CSV for Instant Predictions")
    st.caption(
        "Expected columns: date, product_id, product_name, category, "
        "current_stock, units_sold (plus optional day_of_week/month/is_weekend/is_promo)."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            with st.spinner("Processing file and generating predictions..."):
                result_df = predict_from_uploaded_csv(model, encoders, feature_cols, uploaded_df)

            if result_df.empty:
                st.warning(
                    "No predictions could be generated. Make sure product_id values "
                    "match products the model was trained on, and there's enough "
                    "history per product (at least 7 rows)."
                )
            else:
                st.success(f"Generated predictions for {len(result_df)} product(s).")
                st.dataframe(result_df, use_container_width=True, hide_index=True)

                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Predictions as CSV",
                    csv_out,
                    "demand_predictions.csv",
                    "text/csv",
                )
        except ValueError as e:
            st.error(f"Error processing file: {e}")
        except Exception as e:
            st.error(f"Unexpected error reading file: {e}. Please check the CSV format.")