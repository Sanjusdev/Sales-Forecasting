import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")


def inject_custom_css():
    """Inject clean, simple CSS styling for better UI."""
    st.markdown(
        """
        <style>
        .main {
            background: linear-gradient(180deg, #f8fbff 0%, #eef5ff 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }
        h1, h2, h3 {
            color: #0f172a;
        }
        .card {
            background: #ffffff;
            border: 1px solid #dbeafe;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.05);
            margin-bottom: 1rem;
        }
        .small-note {
            color: #334155;
            font-size: 0.92rem;
        }
        div[data-testid="stButton"] > button {
            background: #2563eb;
            color: #ffffff;
            border: 0;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1rem;
        }
        div[data-testid="stButton"] > button:hover {
            background: #1d4ed8;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #dbeafe;
            border-radius: 12px;
            padding: 0.2rem;
            background: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns and return clean date-sales dataframe."""
    rename_map = {"order_date": "Order Date", "sales": "Sales"}
    df = df.rename(columns=rename_map)

    if "Order Date" not in df.columns or "Sales" not in df.columns:
        raise ValueError("Dataset must contain order_date/sales or Order Date/Sales columns.")

    df = df[["Order Date", "Sales"]].copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce", dayfirst=True)
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Order Date", "Sales"]).drop_duplicates()
    df = df.sort_values("Order Date")
    return df


def aggregate_series(df: pd.DataFrame, level: str) -> pd.Series:
    """Aggregate to monthly or weekly continuous sales series."""
    if level == "Monthly":
        series = df.set_index("Order Date").resample("MS")["Sales"].sum()
        series = series.asfreq("MS", fill_value=0)
    else:
        # Weekly on Monday for consistent week indexing.
        series = df.set_index("Order Date").resample("W-MON")["Sales"].sum()
        series = series.asfreq("W-MON", fill_value=0)
    return series


def train_arima_and_forecast(series: pd.Series, order=(1, 1, 1), months: int = 6):
    """Train ARIMA on full history and forecast next months."""
    model = ARIMA(series, order=order)
    fit = model.fit()
    pred = fit.forecast(steps=months)
    pred.name = "Forecasted Sales"
    return pred


def render_eda(clean_df: pd.DataFrame, series: pd.Series, level: str):
    """Render extra beginner-friendly EDA charts."""
    st.subheader("3) Extended EDA")
    c1, c2, c3 = st.columns(3)
    c1.metric("Observations", f"{len(series):,}")
    c2.metric("Average Sales", f"{series.mean():,.2f}")
    c3.metric("Std. Deviation", f"{series.std():,.2f}")

    st.markdown('<div class="small-note">EDA helps us understand trend, spread, and seasonality before forecasting.</div>', unsafe_allow_html=True)

    # Distribution and boxplot
    fig_dist, axes = plt.subplots(1, 2, figsize=(14, 4))
    sns.histplot(series.values, bins=20, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title(f"{level} Sales Distribution")
    axes[0].set_xlabel("Sales")
    axes[0].set_ylabel("Count")
    sns.boxplot(x=series.values, ax=axes[1], color="#93c5fd")
    axes[1].set_title(f"{level} Sales Boxplot")
    axes[1].set_xlabel("Sales")
    st.pyplot(fig_dist)

    # Rolling mean and rolling std
    window = 12 if level == "Monthly" else 8
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    fig_roll, ax_roll = plt.subplots(figsize=(12, 4))
    ax_roll.plot(series.index, series.values, label=f"{level} Sales", alpha=0.7)
    ax_roll.plot(rolling_mean.index, rolling_mean.values, label=f"Rolling Mean ({window})", linewidth=2)
    ax_roll.plot(rolling_std.index, rolling_std.values, label=f"Rolling Std ({window})", linewidth=2)
    ax_roll.set_title(f"{level} Trend and Volatility")
    ax_roll.set_xlabel("Date")
    ax_roll.set_ylabel("Sales")
    ax_roll.legend()
    st.pyplot(fig_roll)

    # Seasonality views
    season_df = series.reset_index()
    season_df.columns = ["Date", "Sales"]
    if level == "Monthly":
        season_df["Season Bucket"] = season_df["Date"].dt.month_name().str[:3]
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        season_df["Season Bucket"] = pd.Categorical(season_df["Season Bucket"], categories=month_order, ordered=True)
        xlabel = "Month"
        title = "Average Sales by Month (Seasonality)"
    else:
        season_df["Season Bucket"] = season_df["Date"].dt.day_name().str[:3]
        day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        season_df["Season Bucket"] = pd.Categorical(season_df["Season Bucket"], categories=day_order, ordered=True)
        xlabel = "Day of Week (Week Start Index)"
        title = "Average Weekly Sales by Weekday Bucket"

    seasonality = season_df.groupby("Season Bucket", observed=False)["Sales"].mean().reset_index()
    fig_season, ax_season = plt.subplots(figsize=(12, 4))
    sns.barplot(data=seasonality, x="Season Bucket", y="Sales", color="#60a5fa", ax=ax_season)
    ax_season.set_title(title)
    ax_season.set_xlabel(xlabel)
    ax_season.set_ylabel("Average Sales")
    st.pyplot(fig_season)


def main():
    st.set_page_config(page_title="Superstore Sales Forecast", layout="wide")
    inject_custom_css()

    st.title("Superstore Sales Time Series Forecasting")
    st.markdown(
        """
        <div class="card">
            This beginner-friendly app shows historical monthly/weekly sales and forecasts the next periods
            using an ARIMA model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1) Load Dataset")
    uploaded_file = st.file_uploader("Upload Superstore CSV (optional)", type=["csv"])
    use_sample = st.checkbox("Use local file SuperStoreOrders.csv", value=True)

    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("Uploaded dataset loaded successfully.")
    elif use_sample and Path("SuperStoreOrders.csv").exists():
        df = pd.read_csv("SuperStoreOrders.csv")
        st.success("Loaded preloaded dataset: SuperStoreOrders.csv")
    else:
        st.info("Upload a CSV file or keep the local sample option enabled.")

    if df is None:
        return

    try:
        clean_df = clean_raw_data(df)
    except Exception as err:
        st.error(f"Data preparation failed: {err}")
        return

    st.subheader("2) Choose Time Granularity")
    level = st.radio("Select analysis level", options=["Monthly", "Weekly"], horizontal=True)
    sales_series = aggregate_series(clean_df, level)

    st.subheader(f"{level} Historical Sales")
    st.markdown('<div class="small-note">You can switch between Monthly and Weekly views for better insight.</div>', unsafe_allow_html=True)
    fig_hist, ax_hist = plt.subplots(figsize=(12, 4))
    ax_hist.plot(sales_series.index, sales_series.values, marker="o")
    ax_hist.set_title(f"{level} Sales History")
    ax_hist.set_xlabel("Date")
    ax_hist.set_ylabel("Sales")
    st.pyplot(fig_hist)

    render_eda(clean_df, sales_series, level)

    st.subheader("4) Forecast Settings")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_horizon = 6 if level == "Monthly" else 12
        min_horizon = 3 if level == "Monthly" else 4
        steps_to_forecast = st.slider("Forecast steps", min_value=min_horizon, max_value=max_horizon, value=max_horizon)
    with c2:
        p = st.selectbox("AR term (p)", [0, 1, 2, 3], index=1)
    with c3:
        d = st.selectbox("Difference term (d)", [0, 1, 2], index=1)
    with c4:
        q = st.selectbox("MA term (q)", [0, 1, 2, 3], index=1)

    if st.button("Run Forecast"):
        try:
            forecast = train_arima_and_forecast(sales_series, order=(p, d, q), months=steps_to_forecast)
        except Exception as err:
            st.error(f"Forecast failed for ARIMA({p},{d},{q}): {err}")
            return

        st.subheader("5) Forecast Results")
        forecast_df = forecast.reset_index()
        forecast_col = "Month" if level == "Monthly" else "Week"
        forecast_df.columns = [forecast_col, "Forecasted Sales"]
        forecast_df["Forecasted Sales"] = forecast_df["Forecasted Sales"].round(2)

        fig_fc, ax_fc = plt.subplots(figsize=(12, 4))
        ax_fc.plot(sales_series.index, sales_series.values, label=f"Historical {level} Sales")
        ax_fc.plot(forecast.index, forecast.values, marker="o", linestyle="--", label="Forecast")
        ax_fc.set_title(f"Next {steps_to_forecast} {forecast_col}s Forecast (ARIMA({p},{d},{q}))")
        ax_fc.set_xlabel("Date")
        ax_fc.set_ylabel("Sales")
        ax_fc.legend()
        st.pyplot(fig_fc)

        st.write("Forecast Table")
        st.dataframe(forecast_df, use_container_width=True)


if __name__ == "__main__":
    main()
