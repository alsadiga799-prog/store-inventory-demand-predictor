# 📦 Store Inventory Demand Predictor

An AI-powered inventory management system that forecasts product demand using machine learning, helping store managers know exactly when to reorder stock before it runs out.

Built for the **AI for App & Web Development** course — Encrypt-Core Scholarship Program.

## Features

- 🤖 **Random Forest Regression model** trained on historical sales data (seasonality, weekday patterns, promotions, trends) — achieves R² ≈ 0.90
- 📊 **Streamlit Web Dashboard** for executives — overview, per-product forecasts, and CSV upload for instant predictions
- 🖥️ **Flet Desktop App** for warehouse managers — single-product forecasting and batch predictions from CSV
- ⚠️ **Automated reorder alerts** based on projected demand vs. current stock
- 🔄 **Shared inference module** (`forecast.py`) used by both apps — no duplicated logic

## Tech Stack

Python · scikit-learn · pandas · Streamlit · Flet · matplotlib

## Project Structure

See `inventory_project/README.md` for full setup instructions, file structure, and usage guide.

## Quick Start

```bash
cd inventory_project
pip install -r requirements.txt
python generate_data.py
python train_model.py
python -m streamlit run executive_dashboard.py   # Web app
python warehouse_app.py                            # Desktop app
