# Superstore Sales Time Series Forecasting (Beginner Friendly)

This project demonstrates a complete, end-to-end time series forecasting workflow using the **Superstore Sales dataset** (Laiba Anwer Kaggle version structure).

The main goal is to learn forecasting step by step and deploy a simple model with Streamlit.

## Project Overview

You will learn how to:

- load and inspect sales data
- clean and transform it into monthly time series format
- perform easy-to-understand EDA for trend and seasonality
- build baseline and ARIMA forecasting models
- evaluate models with RMSE and MAE
- tune ARIMA `(p, d, q)` parameters
- run a Streamlit app to visualize historical and future sales

## Dataset Description

This project uses only two columns:

- `Order Date` (or `order_date` in this dataset version)
- `Sales` (or `sales`)

The script automatically renames lowercase column names to standard names.

## Project Files

- `time_series_superstore.py` - Full analysis + training pipeline
- `app.py` - Streamlit web app for interactive forecasting
- `requirements.txt` - Python dependencies

## Step-by-Step Workflow

### 1) Data Collection and Exploration

- Read CSV into Pandas DataFrame
- Keep only `Order Date` and `Sales`
- Convert date column to datetime
- Sort by date
- Check missing values, duplicates, data types, and date range
- Estimate rough frequency (daily/weekly/monthly idea)

### 2) Data Cleaning and Transformation

- Remove rows with missing date/sales
- Convert sales to numeric
- Aggregate sales to **monthly totals** using resampling
- Make series continuous with missing months filled as zero
- Detect outliers using simple Z-score and cap extreme values

### 3) Exploratory Data Analysis (EDA)

- Plot monthly sales over time
- Plot 12-month moving average to view trend
- Run ADF test to check stationarity
- Plot ACF and PACF to understand correlation patterns

### 4) Model Development

- Use time-based split (latest months as test)
- Build baseline model: Moving Average
- Build ARIMA model

ARIMA terms in simple words:

- `AR (p)`: uses past values
- `I (d)`: differencing count to remove trend
- `MA (q)`: uses past forecast errors

### 5) Model Evaluation

- Compare models using:
  - RMSE (penalizes large errors more)
  - MAE (average absolute error)
- Plot actual vs predicted values

### 6) Model Optimization

- Perform simple grid search over `(p, d, q)`
- Choose the combination with the lowest RMSE
- Use best model for future forecasting

### 7) Streamlit App

App features:

- Upload CSV or use local `SuperStoreOrders.csv`
- Switch between **Monthly** and **Weekly** analysis
- Show historical sales chart for selected granularity
- Extra EDA: distribution, boxplot, rolling mean/std, seasonality bar chart
- Select forecast horizon (monthly: 3 to 6, weekly: 4 to 12)
- Choose ARIMA `(p, d, q)` values
- Show forecast in graph and table format

## How to Run

## 1. Create and activate virtual environment (recommended)

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

## 2. Install libraries

```powershell
pip install -r requirements.txt
```

## 3. Run training/analysis script

```powershell
python time_series_superstore.py
```

## 4. Run Streamlit app

```powershell
streamlit run app.py
```

## Libraries Used

- pandas
- numpy
- matplotlib
- seaborn
- statsmodels
- streamlit

## Notes for Beginners

- Monthly aggregation is used because it is easier to interpret and model.
- Time-based split is important in forecasting (we should not randomly shuffle time data).
- Start with simple models first (Moving Average), then move to ARIMA.
- Forecasting quality depends on data quality and seasonality patterns.
