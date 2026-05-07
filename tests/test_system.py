"""
Tests for the forecasting system.
Run: pytest tests/ -v
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─── Preprocessing tests ───────────────────────────────────────────

def make_sample_df():
    """Create a minimal sample DataFrame for testing."""
    dates = pd.date_range("2021-01-03", periods=60, freq="W-SUN")
    states = ["TestStateA", "TestStateB"]
    records = []
    for state in states:
        for d in dates:
            records.append({
                "State": state,
                "Date": d,
                "Total": np.random.uniform(1e6, 5e6),
                "Category": "Beverages"
            })
    return pd.DataFrame(records)


def test_fill_missing_dates():
    from utils.data_preprocessor import fill_missing_dates
    df = make_sample_df()
    # Remove a few dates
    df = df.iloc[::3]  # Keep every 3rd row
    filled = fill_missing_dates(df)
    assert len(filled) > len(df), "Should fill in missing weeks"
    assert filled["Total"].isnull().sum() == 0, "No NaN after filling"


def test_time_features():
    from utils.data_preprocessor import add_time_features
    df = make_sample_df()
    df = add_time_features(df)
    assert "month" in df.columns
    assert "day_of_week" in df.columns
    assert "month_sin" in df.columns
    assert df["month"].between(1, 12).all()


def test_lag_features():
    from utils.data_preprocessor import add_lag_features
    df = make_sample_df()
    df = add_lag_features(df, lags=[1, 4])
    assert "lag_1w" in df.columns
    assert "lag_4w" in df.columns
    # First row per state should be NaN for lag_1w
    first_rows = df.groupby("State").first()
    assert first_rows["lag_1w"].isnull().all()


def test_rolling_features():
    from utils.data_preprocessor import add_rolling_features
    df = make_sample_df()
    df = df.sort_values(["State", "Date"])
    df = add_rolling_features(df, windows=[4])
    assert "rolling_mean_4w" in df.columns
    assert "rolling_std_4w" in df.columns


def test_train_val_split():
    from utils.data_preprocessor import train_val_split
    df = make_sample_df()
    train, val = train_val_split(df, val_weeks=8)
    assert len(train) > 0
    assert len(val) > 0
    assert train["Date"].max() < val["Date"].min(), "No data leakage"


# ─── Metrics tests ─────────────────────────────────────────────────

def test_metrics():
    from utils.metrics import compute_metrics
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 310.0])
    m = compute_metrics(y_true, y_pred)
    assert "MAE" in m and "RMSE" in m and "MAPE" in m
    assert m["MAE"] > 0
    assert m["RMSE"] >= m["MAE"]   # RMSE >= MAE always


def test_metrics_perfect():
    from utils.metrics import compute_metrics
    y = np.array([100.0, 200.0, 300.0])
    m = compute_metrics(y, y)
    assert m["MAE"] == 0.0
    assert m["RMSE"] == 0.0


# ─── XGBoost model tests ────────────────────────────────────────────

def test_xgboost_fit_predict():
    from utils.data_preprocessor import add_time_features, add_lag_features, add_rolling_features, add_holiday_flag, fill_missing_dates
    from models.xgboost_model import XGBoostForecaster

    df = make_sample_df()
    df = fill_missing_dates(df)
    df = add_time_features(df)
    df = add_holiday_flag(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = df.dropna(subset=["lag_1w"])

    xgb = XGBoostForecaster()
    xgb.fit(df)
    preds = xgb.predict("TestStateA", steps=8)
    assert len(preds) == 8
    assert not np.all(np.isnan(preds))
    assert (preds >= 0).all()


# ─── API tests ──────────────────────────────────────────────────────

def test_health_endpoint():
    from fastapi.testclient import TestClient
    from api.app import app
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert data["status"] == "ok"


def test_states_endpoint_no_models():
    """Without loaded models, /states should return 503."""
    from fastapi.testclient import TestClient
    from api.app import app
    import api.app as api_module
    # Temporarily unset selector
    orig = api_module.selector
    api_module.selector = None
    api_module.all_states = []
    client = TestClient(app)
    resp = client.get("/states")
    assert resp.status_code == 503
    # Restore
    api_module.selector = orig
