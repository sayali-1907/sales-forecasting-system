"""
XGBoost Forecasting Model.
Uses lag features, rolling statistics, and calendar features.
Recursive multi-step forecasting per state.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
import logging
import joblib
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "lag_1w", "lag_4w", "lag_13w",
    "rolling_mean_4w", "rolling_mean_8w", "rolling_mean_13w",
    "rolling_std_4w", "rolling_std_8w", "rolling_std_13w",
    "day_of_week", "month", "quarter", "week_of_year",
    "is_holiday", "is_month_start", "is_month_end", "is_quarter_end",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]


class XGBoostForecaster:
    """XGBoost model with per-state recursive forecasting."""

    def __init__(self):
        self.model: Optional[xgb.XGBRegressor] = None
        self.scaler = StandardScaler()
        self.state_encoder: Dict[str, int] = {}
        self.train_history: Dict[str, pd.DataFrame] = {}
        self.name = "XGBoost"

    def _encode_states(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["state_enc"] = df["State"].map(self.state_encoder).fillna(-1).astype(int)
        return df

    def fit(self, train_df: pd.DataFrame):
        """Fit a single XGBoost model across all states."""
        self.state_encoder = {s: i for i, s in enumerate(train_df["State"].unique())}

        # Store last N rows per state for recursive forecasting
        for state, grp in train_df.groupby("State"):
            self.train_history[state] = grp.sort_values("Date").tail(30).copy()

        df = self._encode_states(train_df)
        features = FEATURE_COLS + ["state_enc"]
        avail = [c for c in features if c in df.columns]
        df_clean = df.dropna(subset=avail + ["Total"])

        X = df_clean[avail].values
        y = df_clean["Total"].values

        X_scaled = self.scaler.fit_transform(X)

        self.model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=None,
        )
        self.model.fit(X_scaled, y)
        logger.info(f"[XGBoost] Model fitted on {len(df_clean)} samples")

    def _build_features_for_row(
        self, date: pd.Timestamp, state: str, history: pd.Series
    ) -> Dict:
        """Build feature dict for a single future date using rolling history."""
        vals = history.values
        n = len(vals)

        def lag(k):
            return vals[-k] if n >= k else np.nan

        def roll_mean(w):
            return np.nanmean(vals[-w:]) if n > 0 else np.nan

        def roll_std(w):
            return np.nanstd(vals[-w:]) if n > 1 else 0.0

        feat = {
            "lag_1w": lag(1), "lag_4w": lag(4), "lag_13w": lag(13),
            "rolling_mean_4w": roll_mean(4), "rolling_mean_8w": roll_mean(8),
            "rolling_mean_13w": roll_mean(13),
            "rolling_std_4w": roll_std(4), "rolling_std_8w": roll_std(8),
            "rolling_std_13w": roll_std(13),
            "day_of_week": date.dayofweek,
            "month": date.month,
            "quarter": date.quarter,
            "week_of_year": date.isocalendar()[1],
            "is_holiday": 0,  # Simplified - can be enhanced
            "is_month_start": int(date.is_month_start),
            "is_month_end": int(date.is_month_end),
            "is_quarter_end": int(date.is_quarter_end),
            "month_sin": np.sin(2 * np.pi * date.month / 12),
            "month_cos": np.cos(2 * np.pi * date.month / 12),
            "dow_sin": np.sin(2 * np.pi * date.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * date.dayofweek / 7),
            "state_enc": self.state_encoder.get(state, -1),
        }
        return feat

    def predict(self, state: str, steps: int = 8) -> np.ndarray:
        """Recursive multi-step forecast for a state."""
        if self.model is None:
            return np.array([np.nan] * steps)

        hist_df = self.train_history.get(state, pd.DataFrame())
        if hist_df.empty:
            return np.array([np.nan] * steps)

        history = pd.Series(hist_df["Total"].values)
        last_date = hist_df["Date"].max()

        features = FEATURE_COLS + ["state_enc"]
        avail = [c for c in features if c in [
            "lag_1w", "lag_4w", "lag_13w",
            "rolling_mean_4w", "rolling_mean_8w", "rolling_mean_13w",
            "rolling_std_4w", "rolling_std_8w", "rolling_std_13w",
            "day_of_week", "month", "quarter", "week_of_year",
            "is_holiday", "is_month_start", "is_month_end", "is_quarter_end",
            "month_sin", "month_cos", "dow_sin", "dow_cos", "state_enc"
        ]]

        preds = []
        for i in range(steps):
            next_date = last_date + pd.Timedelta(weeks=i + 1)
            feat_dict = self._build_features_for_row(next_date, state, history)
            X = np.array([[feat_dict[c] for c in avail]])
            X_scaled = self.scaler.transform(X)
            pred = float(self.model.predict(X_scaled)[0])
            pred = max(pred, 0)
            preds.append(pred)
            history = pd.concat([history, pd.Series([pred])], ignore_index=True)

        return np.array(preds)

    def predict_all(self, states: List[str], steps: int = 8) -> Dict[str, np.ndarray]:
        return {s: self.predict(s, steps) for s in states}

    def save(self, path: str):
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "state_encoder": self.state_encoder,
                     "train_history": self.train_history}, path)

    def load(self, path: str):
        obj = joblib.load(path)
        self.model = obj["model"]
        self.scaler = obj["scaler"]
        self.state_encoder = obj["state_encoder"]
        self.train_history = obj["train_history"]
