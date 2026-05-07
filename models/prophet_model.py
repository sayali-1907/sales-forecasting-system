"""
Facebook Prophet Forecasting Model per State.
Handles seasonality, trend, and holidays automatically.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class ProphetForecaster:
    """Prophet model trained per state."""

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.last_dates: Dict[str, pd.Timestamp] = {}
        self.name = "Prophet"

    def fit(self, train_df: pd.DataFrame):
        """Fit one Prophet model per state."""
        try:
            from prophet import Prophet
        except ImportError:
            logger.error("Prophet not installed. Run: pip install prophet")
            return

        for state, grp in train_df.groupby("State"):
            prophet_df = grp[["Date", "Total"]].rename(
                columns={"Date": "ds", "Total": "y"}
            ).sort_values("ds")

            # Remove duplicates - take mean if same date
            prophet_df = prophet_df.groupby("ds")["y"].mean().reset_index()
            prophet_df.columns = ["ds", "y"]

            self.last_dates[state] = prophet_df["ds"].max()

            try:
                model = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                    seasonality_mode="multiplicative",
                    changepoint_prior_scale=0.05,
                    seasonality_prior_scale=10,
                )
                model.add_country_holidays(country_name="US")
                model.fit(prophet_df)
                self.models[state] = model
                logger.info(f"[Prophet] {state}: fitted on {len(prophet_df)} points")
            except Exception as e:
                logger.warning(f"[Prophet] {state} failed: {e}")
                self.models[state] = None

    def predict(self, state: str, steps: int = 8) -> np.ndarray:
        """Forecast next `steps` weeks for a state."""
        model = self.models.get(state)
        if model is None:
            return np.array([np.nan] * steps)

        last_date = self.last_dates[state]
        future_dates = [last_date + pd.Timedelta(weeks=i + 1) for i in range(steps)]
        future_df = pd.DataFrame({"ds": future_dates})

        forecast = model.predict(future_df)
        return np.maximum(forecast["yhat"].values, 0)

    def predict_all(self, states: List[str], steps: int = 8) -> Dict[str, np.ndarray]:
        return {s: self.predict(s, steps) for s in states}
