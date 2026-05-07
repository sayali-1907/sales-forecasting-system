"""
Model Selector: Trains all models, evaluates on validation set,
and selects the best model per state based on RMSE.
"""

import pandas as pd
import numpy as np
import logging
import joblib
import os
import json
from typing import Dict, List, Optional

from models.sarima_model import SARIMAForecaster
from models.prophet_model import ProphetForecaster
from models.xgboost_model import XGBoostForecaster
from models.lstm_model import LSTMForecaster
from utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


class ModelSelector:
    """
    Trains SARIMA, Prophet, XGBoost, and LSTM.
    Evaluates each on a hold-out validation set.
    Selects the best model per state by lowest RMSE.
    """

    def __init__(self):
        self.forecasters = {
            "SARIMA": SARIMAForecaster(),
            "Prophet": ProphetForecaster(),
            "XGBoost": XGBoostForecaster(),
            "LSTM": LSTMForecaster(epochs=30),
        }
        self.best_models: Dict[str, str] = {}   # state -> model name
        self.val_metrics: Dict[str, Dict] = {}  # state -> {model -> metrics}
        self.all_states: List[str] = []

    def fit_all(self, train_df: pd.DataFrame):
        """Fit all 4 models on training data."""
        logger.info("=" * 50)
        logger.info("Training all models...")
        self.all_states = train_df["State"].unique().tolist()

        for name, forecaster in self.forecasters.items():
            logger.info(f"\n--- Training {name} ---")
            forecaster.fit(train_df)

        logger.info("All models trained.")

    def evaluate_all(self, val_df: pd.DataFrame):
        """Evaluate each model on validation set and pick best per state."""
        logger.info("\nEvaluating models on validation set...")

        for state in self.all_states:
            state_val = val_df[val_df["State"] == state].sort_values("Date")
            if state_val.empty:
                self.best_models[state] = "XGBoost"
                continue

            actual = state_val["Total"].values
            steps = len(actual)
            state_metrics = {}

            for name, forecaster in self.forecasters.items():
                preds = forecaster.predict(state, steps=steps)
                if np.isnan(preds).all():
                    state_metrics[name] = {"MAE": np.inf, "RMSE": np.inf, "MAPE": np.inf}
                else:
                    preds = np.where(np.isnan(preds), np.nanmean(preds), preds)
                    state_metrics[name] = compute_metrics(actual, preds[:steps])

            self.val_metrics[state] = state_metrics

            # Select best by RMSE
            best = min(state_metrics, key=lambda m: state_metrics[m]["RMSE"])
            self.best_models[state] = best
            logger.info(f"{state}: Best={best} | " +
                        " | ".join(f"{m}:RMSE={state_metrics[m]['RMSE']:.0f}"
                                   for m in state_metrics))

    def predict_best(self, state: str, steps: int = 8) -> np.ndarray:
        """Use the best model for a given state to forecast."""
        model_name = self.best_models.get(state, "XGBoost")
        forecaster = self.forecasters[model_name]
        return forecaster.predict(state, steps=steps)

    def predict_all_states(self, steps: int = 8) -> pd.DataFrame:
        """Generate 8-week forecasts for all states using best models."""
        records = []
        for state in self.all_states:
            model_name = self.best_models.get(state, "XGBoost")
            forecaster = self.forecasters[model_name]
            preds = forecaster.predict(state, steps=steps)
            for i, pred in enumerate(preds, 1):
                records.append({
                    "State": state,
                    "Forecast_Week": i,
                    "Predicted_Sales": round(float(pred), 2),
                    "Best_Model": model_name,
                })
        return pd.DataFrame(records)

    def get_model_for_state(self, state: str) -> str:
        return self.best_models.get(state, "XGBoost")

    def summary(self) -> pd.DataFrame:
        """Summary table of best models and metrics across states."""
        rows = []
        for state in self.all_states:
            best = self.best_models.get(state, "N/A")
            metrics = self.val_metrics.get(state, {}).get(best, {})
            rows.append({
                "State": state, "Best_Model": best,
                "Val_MAE": metrics.get("MAE", np.nan),
                "Val_RMSE": metrics.get("RMSE", np.nan),
                "Val_MAPE": metrics.get("MAPE", np.nan),
            })
        return pd.DataFrame(rows)

    def save(self, directory: str):
        """Persist selector state to disk."""
        os.makedirs(directory, exist_ok=True)

        # Save non-LSTM models
        joblib.dump(self.forecasters["SARIMA"].models,
                    os.path.join(directory, "sarima_models.pkl"))
        joblib.dump({
            "models": self.forecasters["Prophet"].models,
            "last_dates": self.forecasters["Prophet"].last_dates,
        }, os.path.join(directory, "prophet_models.pkl"))
        self.forecasters["XGBoost"].save(os.path.join(directory, "xgboost_model.pkl"))
        self.forecasters["LSTM"].save(os.path.join(directory, "lstm_models"))

        # Save selector metadata
        meta = {
            "best_models": self.best_models,
            "val_metrics": {s: {m: {k: (v if not (isinstance(v, float) and np.isnan(v)) else None)
                                     for k, v in mets.items()}
                                for m, mets in mods.items()}
                            for s, mods in self.val_metrics.items()},
            "all_states": self.all_states,
        }
        with open(os.path.join(directory, "selector_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Models saved to {directory}")

    def load(self, directory: str):
        """Load selector state from disk."""
        with open(os.path.join(directory, "selector_meta.json")) as f:
            meta = json.load(f)
        self.best_models = meta["best_models"]
        self.val_metrics = meta["val_metrics"]
        self.all_states = meta["all_states"]

        # Load SARIMA
        self.forecasters["SARIMA"].models = joblib.load(
            os.path.join(directory, "sarima_models.pkl"))

        # Load Prophet
        p = joblib.load(os.path.join(directory, "prophet_models.pkl"))
        self.forecasters["Prophet"].models = p["models"]
        self.forecasters["Prophet"].last_dates = p["last_dates"]

        # Load XGBoost
        self.forecasters["XGBoost"].load(os.path.join(directory, "xgboost_model.pkl"))

        # Load LSTM
        self.forecasters["LSTM"].load(os.path.join(directory, "lstm_models"))

        logger.info(f"Models loaded from {directory}")
