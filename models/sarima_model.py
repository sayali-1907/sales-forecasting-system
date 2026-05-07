"""
Fast SARIMA Forecasting Model per State
Optimized for assignment/demo usage.
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import logging
from typing import Dict, List

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


def select_arima_order(series):
    """
    Fast fixed SARIMA configuration.
    Avoids expensive grid search.
    """
    return (1, 1, 1), (0, 1, 0, 12)


class SARIMAForecaster:
    """Fast SARIMA model trained per state."""

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.orders: Dict[str, tuple] = {}
        self.name = "SARIMA"

    def fit(self, train_df: pd.DataFrame):
        """
        Fit SARIMA model for each state.
        """

        for state, grp in train_df.groupby("State"):

            try:
                # Prepare weekly series
                series = (
                    grp.set_index("Date")["Total"]
                    .sort_index()
                    .asfreq("W-SUN")
                    .interpolate()
                )

                order, seasonal = select_arima_order(series)

                self.orders[state] = (order, seasonal)

                model = SARIMAX(
                    series,
                    order=order,
                    seasonal_order=seasonal,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )

                fitted = model.fit(
                    disp=False,
                    maxiter=20
                )

                self.models[state] = fitted

                logger.info(
                    f"[SARIMA] {state} trained successfully"
                )

            except Exception as e:

                logger.warning(
                    f"[SARIMA] {state} failed: {e}"
                )

                self.models[state] = None

    def predict(self, state: str, steps: int = 8) -> np.ndarray:
        """
        Forecast future weeks for one state.
        """

        model = self.models.get(state)

        if model is None:
            return np.array([np.nan] * steps)

        forecast = model.forecast(steps=steps)

        return np.maximum(forecast.values, 0)

    def predict_all(
        self,
        states: List[str],
        steps: int = 8
    ) -> Dict[str, np.ndarray]:

        return {
            state: self.predict(state, steps)
            for state in states
        }