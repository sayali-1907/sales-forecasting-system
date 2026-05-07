"""
LSTM Deep Learning Forecasting Model.
Uses sliding window sequences per state.
"""

import numpy as np
import pandas as pd
import logging
import joblib
import os
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

SEQUENCE_LEN = 12  # 12 weeks lookback
FEATURE_COLS = [
    "Total", "day_of_week", "month", "week_of_year",
    "is_holiday", "month_sin", "month_cos",
    "rolling_mean_4w", "rolling_mean_8w",
    "lag_1w", "lag_4w",
]


def build_sequences(df: pd.DataFrame, seq_len: int = SEQUENCE_LEN) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sliding window sequences from sorted series."""
    avail = [c for c in FEATURE_COLS if c in df.columns]
    data = df[avail].values
    target_idx = 0  # "Total" is first feature

    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i: i + seq_len])
        y.append(data[i + seq_len, target_idx])
    return np.array(X), np.array(y)


class LSTMForecaster:
    """LSTM model trained per state."""

    def __init__(self, seq_len: int = SEQUENCE_LEN, epochs: int = 30, batch_size: int = 16):
        self.seq_len = seq_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.models: Dict[str, object] = {}
        self.scalers: Dict[str, object] = {}
        self.last_sequences: Dict[str, np.ndarray] = {}
        self.name = "LSTM"

    def _build_model(self, input_shape: Tuple):
        """Build LSTM architecture."""
        try:
            from tensorflow import keras
            from tensorflow.keras import layers

            model = keras.Sequential([
                layers.Input(shape=input_shape),
                layers.LSTM(64, return_sequences=True),
                layers.Dropout(0.2),
                layers.LSTM(32),
                layers.Dropout(0.2),
                layers.Dense(16, activation="relu"),
                layers.Dense(1),
            ])
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                          loss="mse", metrics=["mae"])
            return model
        except ImportError:
            logger.error("TensorFlow not installed.")
            return None

    def fit(self, train_df: pd.DataFrame):
        """Fit one LSTM per state."""
        try:
            from sklearn.preprocessing import MinMaxScaler
            from tensorflow.keras.callbacks import EarlyStopping
        except ImportError:
            logger.error("TensorFlow/sklearn not installed.")
            return

        for state, grp in train_df.groupby("State"):
            grp = grp.sort_values("Date").reset_index(drop=True)
            avail = [c for c in FEATURE_COLS if c in grp.columns]
            data = grp[avail].fillna(0).values

            if len(data) < self.seq_len + 5:
                logger.warning(f"[LSTM] {state}: insufficient data ({len(data)} rows), skipping.")
                self.models[state] = None
                continue

            scaler = MinMaxScaler()
            data_scaled = scaler.fit_transform(data)
            self.scalers[state] = scaler

            X, y = build_sequences(pd.DataFrame(data_scaled, columns=avail), self.seq_len)

            if len(X) < 10:
                self.models[state] = None
                continue

            model = self._build_model((X.shape[1], X.shape[2]))
            if model is None:
                self.models[state] = None
                continue

            callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
            model.fit(
                X, y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.1,
                callbacks=callbacks,
                verbose=0,
            )
            self.models[state] = model

            # Store last sequence for recursive forecasting
            last_seq = data_scaled[-self.seq_len:]
            self.last_sequences[state] = last_seq

            logger.info(f"[LSTM] {state}: trained on {len(X)} sequences")

    def predict(self, state: str, steps: int = 8) -> np.ndarray:
        """Recursive multi-step LSTM forecast."""
        model = self.models.get(state)
        scaler = self.scalers.get(state)
        last_seq = self.last_sequences.get(state)

        if model is None or scaler is None or last_seq is None:
            return np.array([np.nan] * steps)

        n_features = last_seq.shape[1]
        current_seq = last_seq.copy()
        preds = []

        for _ in range(steps):
            X_input = current_seq[np.newaxis, :, :]  # (1, seq_len, features)
            pred_scaled = model.predict(X_input, verbose=0)[0, 0]

            # Unscale using the "Total" column (index 0)
            dummy = np.zeros((1, n_features))
            dummy[0, 0] = pred_scaled
            pred_actual = scaler.inverse_transform(dummy)[0, 0]
            preds.append(max(pred_actual, 0))

            # Shift sequence: append new step
            new_step = current_seq[-1].copy()
            new_step[0] = pred_scaled   # Update "Total" in scaled space
            current_seq = np.vstack([current_seq[1:], new_step])

        return np.array(preds)

    def predict_all(self, states: List[str], steps: int = 8) -> Dict[str, np.ndarray]:
        return {s: self.predict(s, steps) for s in states}

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        for state, model in self.models.items():
            if model is not None:
                safe = state.replace(" ", "_")
                model.save(os.path.join(directory, f"lstm_{safe}.keras"))
        joblib.dump({
            "scalers": self.scalers,
            "last_sequences": self.last_sequences,
        }, os.path.join(directory, "lstm_meta.pkl"))

    def load(self, directory: str):
        try:
            from tensorflow.keras.models import load_model
        except ImportError:
            return
        meta = joblib.load(os.path.join(directory, "lstm_meta.pkl"))
        self.scalers = meta["scalers"]
        self.last_sequences = meta["last_sequences"]
        for state in self.scalers:
            safe = state.replace(" ", "_")
            path = os.path.join(directory, f"lstm_{safe}.keras")
            if os.path.exists(path):
                self.models[state] = load_model(path)
