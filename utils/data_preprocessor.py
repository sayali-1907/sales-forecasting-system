"""
Data Preprocessor: Handles loading, cleaning, and feature engineering
for the sales forecasting system.
"""

import pandas as pd
import numpy as np
import holidays
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw sales data from Excel file."""
    df = pd.read_excel(filepath)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    logger.info(f"Loaded {len(df)} rows | {df['State'].nunique()} states | "
                f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    return df


def fill_missing_dates(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """
    Ensure each state has a complete weekly time series.
    Missing weeks are forward-filled then back-filled.
    """
    all_frames = []
    for state, grp in df.groupby("State"):
        grp = grp.set_index("Date").sort_index()
        # Resample to weekly frequency (Sunday end of week)
        grp_resampled = grp["Total"].resample(freq).mean()
        # Forward fill then back fill missing values
        grp_resampled = grp_resampled.interpolate(method="time").bfill().ffill()
        frame = grp_resampled.reset_index()
        frame.columns = ["Date", "Total"]
        frame["State"] = state
        frame["Category"] = grp["Category"].iloc[0] if "Category" in grp.columns else "Beverages"
        all_frames.append(frame)

    result = pd.concat(all_frames, ignore_index=True)
    logger.info(f"After date filling: {len(result)} rows")
    return result


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and time-based features."""
    df = df.copy()
    df["day_of_week"] = df["Date"].dt.dayofweek          # 0=Mon ... 6=Sun
    df["day_of_month"] = df["Date"].dt.day
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["month"] = df["Date"].dt.month
    df["quarter"] = df["Date"].dt.quarter
    df["year"] = df["Date"].dt.year
    df["is_month_start"] = df["Date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["Date"].dt.is_month_end.astype(int)
    df["is_quarter_end"] = df["Date"].dt.is_quarter_end.astype(int)

    # Cyclical encoding for month and day-of-week to preserve circular nature
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_holiday_flag(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    """Add US federal holiday flag."""
    df = df.copy()
    years = df["Date"].dt.year.unique().tolist()
    us_holidays = set()
    for yr in years:
        us_holidays.update(holidays.country_holidays(country, years=yr).keys())
    df["is_holiday"] = df["Date"].dt.date.isin(us_holidays).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, lags: list = [1, 4, 13]) -> pd.DataFrame:
    """
    Add lag features per state.
    Default lags: 1 week, 4 weeks (~1 month), 13 weeks (~quarter)
    Note: Original assignment mentions t-1, t-7, t-30 (days); 
          adapted to weekly equivalents: 1w, 4w, 13w.
    """
    df = df.copy().sort_values(["State", "Date"])
    for lag in lags:
        df[f"lag_{lag}w"] = df.groupby("State")["Total"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = [4, 8, 13]) -> pd.DataFrame:
    """Add rolling mean and std per state."""
    df = df.copy().sort_values(["State", "Date"])
    for win in windows:
        rolled = df.groupby("State")["Total"].transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"rolling_mean_{win}w"] = rolled
        rolled_std = df.groupby("State")["Total"].transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).std()
        )
        df[f"rolling_std_{win}w"] = rolled_std.fillna(0)
    return df


def preprocess(filepath: str) -> pd.DataFrame:
    """Full preprocessing pipeline."""
    df = load_data(filepath)
    df = fill_missing_dates(df)
    df = add_time_features(df)
    df = add_holiday_flag(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = df.dropna(subset=["lag_1w"])   # Drop rows without at least 1-week lag
    logger.info(f"Preprocessed dataset shape: {df.shape}")
    return df


def train_val_split(
    df: pd.DataFrame,
    val_weeks: int = 8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Time-series aware train/validation split with NO data leakage.
    Uses the last `val_weeks` weeks as validation set.
    """
    cutoff = df["Date"].max() - pd.Timedelta(weeks=val_weeks)
    train = df[df["Date"] <= cutoff].copy()
    val = df[df["Date"] > cutoff].copy()
    logger.info(f"Train: {len(train)} rows ({train['Date'].min().date()} to {train['Date'].max().date()})")
    logger.info(f"Val:   {len(val)} rows ({val['Date'].min().date()} to {val['Date'].max().date()})")
    return train, val


if __name__ == "__main__":
    df = preprocess("../data/sales_data.xlsx")
    print(df.head())
    print(df.columns.tolist())
