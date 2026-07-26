"""
warehouse_app.py
------------------
Flet DESKTOP app for WAREHOUSE MANAGERS.

Run with: flet run warehouse_app.py
(or: python warehouse_app.py)

Features:
- Select a product and see forecasted demand + reorder alert
- Upload a sales CSV and get predictions for all products
- Clean, simple desktop UI
"""

import flet as ft
import pandas as pd

from forecast import (
    load_artifacts,
    get_product_list,
    forecast_horizon,
    check_reorder_alert,
    predict_from_uploaded_csv,
)

try:
    MODEL, ENCODERS, FEATURE_COLS, PRODUCTS_DF, SNAPSHOT_DF = load_artifacts()
    LOAD_ERROR = None
except FileNotFoundError as e:
    MODEL = ENCODERS = FEATURE_COLS = PRODUCTS_DF = SNAPSHOT_DF = None
    LOAD_ERROR = str(e)


def main(page: ft.Page):
    page.title = "Inventory Demand Predictor — Warehouse Manager"
    page.window.width = 1000
    page.window.height = 750
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO
    page.theme_mode = ft.ThemeMode.LIGHT

    if LOAD_ERROR:
        page.add(
            ft.Text(
                "⚠️ Model files not found. Please run train_model.py first.",
                color=ft.Colors.RED,
                size=18,
                weight=ft.FontWeight.BOLD,
            ),
            ft.Text(str(LOAD_ERROR)),
        )
        return

    # ---------------- Header ----------------
    page.add(
        ft.Text("📦 Store Inventory Demand Predictor", size=26, weight=ft.FontWeight.BOLD),
        ft.Text("Warehouse Manager View", size=14, color=ft.Colors.GREY_600),
        ft.Divider(),
    )

    # ---------------- Section 1: Single product forecast ----------------
    product_options = get_product_list(PRODUCTS_DF)
    dropdown = ft.Dropdown(
        label="Select Product",
        width=350,
        options=[
            ft.dropdown.Option(key=pid, text=f"{name} ({pid})")
            for pid, name in product_options
        ],
    )

    horizon_field = ft.TextField(
        label="Forecast horizon (days)", value="7", width=200, keyboard_type=ft.KeyboardType.NUMBER
    )
    promo_checkbox = ft.Checkbox(label="Promotion running?", value=False)

    result_column = ft.Column(spacing=8)

    def run_forecast(e):
        result_column.controls.clear()

        if not dropdown.value:
            result_column.controls.append(
                ft.Text("Please select a product first.", color=ft.Colors.RED)
            )
            page.update()
            return

        try:
            days = int(horizon_field.value)
            if days <= 0:
                raise ValueError
        except (ValueError, TypeError):
            result_column.controls.append(
                ft.Text("Please enter a valid positive number of days.", color=ft.Colors.RED)
            )
            page.update()
            return

        # Show a loading indicator while the forecast computes (best practice: latency management)
        result_column.controls.append(ft.ProgressRing(width=24, height=24))
        page.update()

        snap_row = SNAPSHOT_DF[SNAPSHOT_DF["product_id"] == dropdown.value].iloc[0]
        fc_df = forecast_horizon(
            MODEL, ENCODERS, FEATURE_COLS, snap_row, days=days, is_promo=int(promo_checkbox.value)
        )
        needs_reorder, projected_demand, message = check_reorder_alert(
            snap_row["current_stock"], fc_df, safety_days=min(days, 7)
        )

        result_column.controls.clear()

        alert_color = ft.Colors.ORANGE_700 if needs_reorder else ft.Colors.GREEN_700
        alert_bg = ft.Colors.ORANGE_50 if needs_reorder else ft.Colors.GREEN_50

        result_column.controls.append(
            ft.Container(
                content=ft.Text(message, color=alert_color, weight=ft.FontWeight.BOLD),
                bgcolor=alert_bg,
                padding=12,
                border_radius=8,
            )
        )

        # forecast table
        rows = [
            ft.DataRow(cells=[ft.DataCell(ft.Text(r["date"])), ft.DataCell(ft.Text(str(r["predicted_demand"])))])
            for _, r in fc_df.iterrows()
        ]
        result_column.controls.append(
            ft.DataTable(
                columns=[ft.DataColumn(ft.Text("Date")), ft.DataColumn(ft.Text("Predicted Demand"))],
                rows=rows,
            )
        )
        page.update()

    forecast_button = ft.ElevatedButton("Run Forecast", icon=ft.Icons.INSIGHTS, on_click=run_forecast)

    page.add(
        ft.Text("🔮 Single Product Forecast", size=18, weight=ft.FontWeight.BOLD),
        ft.Row([dropdown, horizon_field, promo_checkbox], wrap=True),
        forecast_button,
        result_column,
        ft.Divider(),
    )

    # ---------------- Section 2: Upload CSV for batch predictions ----------------
    upload_status = ft.Text("")
    upload_table = ft.Column()

    def on_file_picked(e=None):
        upload_table.controls.clear()
        file_path = file_path_field.value.strip().strip('"')

        if not file_path:
            upload_status.value = "Please type or paste a CSV file path first."
            upload_status.color = ft.Colors.RED
            page.update()
            return

        upload_status.value = "Processing file..."
        upload_status.color = ft.Colors.GREY_700
        upload_table.controls.append(ft.ProgressRing(width=24, height=24))
        page.update()

        try:
            uploaded_df = pd.read_csv(file_path)
            result_df = predict_from_uploaded_csv(MODEL, ENCODERS, FEATURE_COLS, uploaded_df)
            upload_table.controls.clear()

            if result_df.empty:
                upload_status.value = (
                    "⚠️ No predictions generated. Check that product_id values match "
                    "known products and there's at least 7 days of history per product."
                )
                upload_status.color = ft.Colors.ORANGE_700
            else:
                upload_status.value = f"✅ Generated predictions for {len(result_df)} product(s)."
                upload_status.color = ft.Colors.GREEN_700

                header = ft.Row([
                    ft.Text("Product", weight=ft.FontWeight.BOLD, width=220),
                    ft.Text("Predicted Demand (Tomorrow)", weight=ft.FontWeight.BOLD, width=220),
                    ft.Text("Current Stock", weight=ft.FontWeight.BOLD, width=150),
                    ft.Text("Status", weight=ft.FontWeight.BOLD, width=150),
                ])
                upload_table.controls.append(header)

                for _, row in result_df.iterrows():
                    needs_reorder = row["predicted_demand_tomorrow"] > row["current_stock"]
                    status_text = "⚠️ Reorder" if needs_reorder else "✅ OK"
                    status_color = ft.Colors.ORANGE_700 if needs_reorder else ft.Colors.GREEN_700
                    upload_table.controls.append(
                        ft.Row([
                            ft.Text(row["product_name"], width=220),
                            ft.Text(str(row["predicted_demand_tomorrow"]), width=220),
                            ft.Text(str(row["current_stock"]), width=150),
                            ft.Text(status_text, color=status_color, width=150),
                        ])
                    )
        except ValueError as ve:
            upload_table.controls.clear()
            upload_status.value = f"❌ Error: {ve}"
            upload_status.color = ft.Colors.RED
        except Exception as ex:
            upload_table.controls.clear()
            upload_status.value = f"❌ Unexpected error reading file: {ex}"
            upload_status.color = ft.Colors.RED

        page.update()

    file_path_field = ft.TextField(
        label="CSV file path",
        hint_text=r"e.g. C:\Users\PC\Desktop\inventory_project\sales_data.csv",
        width=600,
    )
    upload_button = ft.ElevatedButton(
        "Load & Predict",
        icon=ft.Icons.UPLOAD_FILE,
        on_click=on_file_picked,
    )

    page.add(
        ft.Text("📁 Batch Prediction from CSV File", size=18, weight=ft.FontWeight.BOLD),
        ft.Text(
            "Type or paste the full path to a sales CSV (columns: date, product_id, "
            "product_name, category, current_stock, units_sold).",
            size=12,
            color=ft.Colors.GREY_600,
        ),
        ft.Row([file_path_field, upload_button]),
        upload_status,
        upload_table,
    )


if __name__ == "__main__":
    ft.app(target=main)