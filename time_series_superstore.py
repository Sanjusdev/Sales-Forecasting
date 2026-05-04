"""
Beginner-friendly end-to-end time series forecasting on Superstore Sales data.
Dataset expected columns: order_date and sales (mapped to Order Date and Sales).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


def load_and_check_data(file_path: str) -> pd.DataFrame:
    """Load CSV, keep required columns, and do basic checks."""
    df = pd.read_csv(file_path)

    # This Kaggle version uses lowercase names. We rename to beginner-friendly names.
    rename_map = {"order_date": "Order Date", "sales": "Sales"}
    df = df.rename(columns=rename_map)

    required_columns = ["Order Date", "Sales"]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Required columns not found: {missing_cols}")

    df = df[required_columns].copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce", dayfirst=True)
    df = df.sort_values("Order Date").reset_index(drop=True)

    print("\n--- Basic Dataset Checks ---")
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nData types:\n", df.dtypes)
    print("\nDate range:", df["Order Date"].min(), "to", df["Order Date"].max())

    # Quick frequency idea from median date gap
    date_diff = df["Order Date"].dropna().sort_values().diff().dt.days
    median_gap = date_diff.median()
    print("\nEstimated raw date frequency gap (median days):", median_gap)
    if median_gap <= 1:
        print("Likely frequency: Daily")
    elif median_gap <= 7:
        print("Likely frequency: Weekly / irregular frequent")
    else:
        print("Likely frequency: Monthly or less frequent")
    return df


def clean_and_transform(df: pd.DataFrame) -> pd.Series:
    """Handle missing data and aggregate into monthly sales."""
    df = df.dropna(subset=["Order Date", "Sales"]).copy()
    df = df.drop_duplicates()
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Sales"])

    # Monthly aggregation (month start frequency)
    monthly_sales = df.set_index("Order Date").resample("MS")["Sales"].sum()

    # Make sure all months are present (continuous time series)
    monthly_sales = monthly_sales.asfreq("MS", fill_value=0)

    print("\n--- Monthly Series Info ---")
    print("Months:", len(monthly_sales))
    print("Missing values:", monthly_sales.isna().sum())
    print("Start:", monthly_sales.index.min(), "End:", monthly_sales.index.max())
    return monthly_sales


def detect_and_handle_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Detect outliers with Z-score and cap extreme values."""
    s = series.copy()
    mean_val = s.mean()
    std_val = s.std()
    if std_val == 0:
        return s

    z_scores = (s - mean_val) / std_val
    outlier_mask = z_scores.abs() > threshold
    print(f"\nOutliers detected (|Z| > {threshold}):", int(outlier_mask.sum()))

    if (~outlier_mask).any():
        lower = s[~outlier_mask].min()
        upper = s[~outlier_mask].max()
        s[outlier_mask & (s < lower)] = lower
        s[outlier_mask & (s > upper)] = upper
    return s


def run_eda(monthly_sales: pd.Series) -> None:
    """Create key EDA plots and stationarity checks."""
    plt.figure(figsize=(12, 5))
    plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
    plt.title("Monthly Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.show()

    rolling_12 = monthly_sales.rolling(window=12).mean()
    plt.figure(figsize=(12, 5))
    plt.plot(monthly_sales.index, monthly_sales.values, label="Monthly Sales")
    plt.plot(rolling_12.index, rolling_12.values, label="12-Month Moving Average", linewidth=2)
    plt.title("Trend View")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.show()

    adf_result = adfuller(monthly_sales)
    print("\n--- ADF Test ---")
    print("ADF Statistic:", adf_result[0])
    print("p-value:", adf_result[1])
    if adf_result[1] < 0.05:
        print("Interpretation: series is likely stationary.")
    else:
        print("Interpretation: series is likely non-stationary (trend/seasonality present).")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    lags = min(24, len(monthly_sales) - 1)
    plot_acf(monthly_sales, ax=axes[0], lags=lags)
    plot_pacf(monthly_sales, ax=axes[1], lags=lags, method="ywm")
    axes[0].set_title("ACF Plot")
    axes[1].set_title("PACF Plot")
    plt.tight_layout()
    plt.show()


def split_time_series(series: pd.Series, test_months: int = 6):
    """Time-based split: first part for training, latest months for testing."""
    if len(series) <= test_months:
        raise ValueError("Not enough data for requested test size.")
    train = series.iloc[:-test_months]
    test = series.iloc[-test_months:]
    return train, test


def moving_average_forecast(train: pd.Series, test: pd.Series, window: int = 3) -> pd.Series:
    """Baseline model: forecast with latest moving average value."""
    last_ma = train.rolling(window=window).mean().iloc[-1]
    if np.isnan(last_ma):
        last_ma = train.mean()
    return pd.Series([last_ma] * len(test), index=test.index, name="MovingAvg")


def arima_forecast(train: pd.Series, test: pd.Series, order=(1, 1, 1)) -> pd.Series:
    """Fit ARIMA and predict test horizon."""
    model = ARIMA(train, order=order)
    fit = model.fit()
    pred = fit.forecast(steps=len(test))
    pred.index = test.index
    pred.name = "ARIMA"
    return pred


def evaluate(actual: pd.Series, pred: pd.Series, name: str) -> dict:
    """Return RMSE and MAE for a model."""
    rmse = np.sqrt(np.mean((actual - pred) ** 2))
    mae = np.mean(np.abs(actual - pred))
    return {"Model": name, "RMSE": rmse, "MAE": mae}


def grid_search_arima(train: pd.Series, test: pd.Series, p_vals, d_vals, q_vals):
    """Simple manual ARIMA tuning via grid search."""
    rows = []
    best_order = None
    best_rmse = float("inf")

    for p in p_vals:
        for d in d_vals:
            for q in q_vals:
                order = (p, d, q)
                try:
                    pred = arima_forecast(train, test, order=order)
                    rmse = np.sqrt(np.mean((test - pred) ** 2))
                    mae = np.mean(np.abs(test - pred))
                    rows.append({"order": order, "RMSE": rmse, "MAE": mae})
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_order = order
                except Exception:
                    continue

    result_df = pd.DataFrame(rows).sort_values("RMSE")
    return best_order, result_df


def plot_predictions(train, test, ma_pred, arima_pred):
    """Plot train, test actual, and both model forecasts."""
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train.values, label="Train")
    plt.plot(test.index, test.values, label="Actual Test", marker="o")
    plt.plot(ma_pred.index, ma_pred.values, label="Moving Average Forecast", linestyle="--")
    plt.plot(arima_pred.index, arima_pred.values, label="ARIMA Forecast", linestyle="--")
    plt.title("Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.show()


def forecast_future(series: pd.Series, order=(1, 1, 1), months: int = 6) -> pd.Series:
    """Train ARIMA on full history and forecast next months."""
    fit = ARIMA(series, order=order).fit()
    future = fit.forecast(steps=months)
    future.name = "Forecast"
    return future


def main():
    data_path = Path("SuperStoreOrders.csv")
    if not data_path.exists():
        print("Dataset not found. Place it as SuperStoreOrders.csv in this folder.")
        return

    # 1) Data collection and exploration
    df = load_and_check_data(str(data_path))

    # 2) Cleaning and transformation
    monthly_sales = clean_and_transform(df)
    monthly_sales = detect_and_handle_outliers_zscore(monthly_sales, threshold=3.0)

    # 3) EDA
    run_eda(monthly_sales)

    # 4) Model development
    train, test = split_time_series(monthly_sales, test_months=6)
    ma_pred = moving_average_forecast(train, test, window=3)
    arima_initial_order = (1, 1, 1)
    arima_pred = arima_forecast(train, test, order=arima_initial_order)

    # 5) Model evaluation
    results = pd.DataFrame(
        [
            evaluate(test, ma_pred, "Moving Average"),
            evaluate(test, arima_pred, f"ARIMA{arima_initial_order}"),
        ]
    )
    print("\n--- Model Comparison ---")
    print(results)
    plot_predictions(train, test, ma_pred, arima_pred)

    # 6) ARIMA optimization
    p_vals = [0, 1, 2, 3]
    d_vals = [0, 1]
    q_vals = [0, 1, 2, 3]
    best_order, tuning = grid_search_arima(train, test, p_vals, d_vals, q_vals)
    print("\n--- ARIMA Tuning (Top Results) ---")
    print(tuning.head(10))
    print("Best order:", best_order)

    if best_order is None:
        best_order = arima_initial_order

    future = forecast_future(monthly_sales, order=best_order, months=6)
    print("\n--- Next 6 Months Forecast ---")
    print(future)


if __name__ == "__main__":
    main()
