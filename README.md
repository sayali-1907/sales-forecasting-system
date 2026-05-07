# 📈 End-to-End Sales Forecasting System

A production-ready time series forecasting system that trains multiple ML models, auto-selects the best per state, and serves predictions via a REST API.

---

## 📁 Project Structure

```
forecasting_system/
├── data/
│   └── sales_data.xlsx          # Source data (43 US states, 2019–2023)
├── models/
│   ├── sarima_model.py          # SARIMA / SARIMA with auto order selection
│   ├── prophet_model.py         # Facebook Prophet
│   ├── xgboost_model.py         # XGBoost with lag & rolling features
│   ├── lstm_model.py            # LSTM deep learning (TensorFlow)
│   └── model_selector.py       # Trains all 4, evaluates, picks best per state
├── utils/
│   ├── data_preprocessor.py    # Loading, cleaning, feature engineering
│   └── metrics.py              # MAE, RMSE, MAPE
├── api/
│   └── app.py                   # FastAPI application
├── tests/
│   └── test_system.py           # Pytest unit tests
├── notebooks/
│   └── EDA_and_Demo.ipynb       # Exploratory analysis + demo
├── train.py                     # Training pipeline (run this first)
├── main.py                      # API server entry point
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Prophet and TensorFlow may take a few minutes to install.

### 2. Train All Models

```bash
python train.py
```

This will:
- Load & preprocess `data/sales_data.xlsx`
- Fill missing dates using time interpolation
- Engineer lag, rolling, calendar, and holiday features
- Train SARIMA, Prophet, XGBoost, and LSTM for all 43 states
- Evaluate on a held-out 8-week validation set
- Auto-select the best model per state (lowest RMSE)
- Save 8-week forecasts to `outputs/8week_forecasts.csv`
- Save all models to `saved_models/`
- Generate comparison plots in `plots/`

### 3. Start the API Server

```bash
python main.py
```

API available at: **http://localhost:8000**  
Interactive docs: **http://localhost:8000/docs**

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/states` | List all 43 available states |
| `GET` | `/forecast/{state}` | 8-week forecast for one state |
| `POST` | `/forecast/batch` | Batch forecast for multiple states |
| `GET` | `/forecast/all/states` | Forecasts for ALL states |
| `GET` | `/models/summary` | Validation metrics per state |
| `GET` | `/models/best` | Best model per state |
| `POST` | `/retrain` | Trigger background retraining |

### Example Requests

```bash
# Health check
curl http://localhost:8000/health

# Forecast for California (default 8 weeks)
curl http://localhost:8000/forecast/California

# Forecast for California — 12 weeks
curl "http://localhost:8000/forecast/California?weeks=12"

# Batch forecast
curl -X POST http://localhost:8000/forecast/batch \
  -H "Content-Type: application/json" \
  -d '{"states": ["California", "Texas", "New York"], "weeks": 8}'

# All states forecast
curl http://localhost:8000/forecast/all/states

# Model summary
curl http://localhost:8000/models/summary
```

### Example Response

```json
{
  "state": "California",
  "best_model": "Prophet",
  "forecast_horizon_weeks": 8,
  "generated_at": "2024-01-15T10:30:00Z",
  "forecasts": [
    {"week": 1, "date": "2024-01-22", "predicted_sales": 489234567.89},
    {"week": 2, "date": "2024-01-29", "predicted_sales": 502345678.12},
    ...
  ]
}
```

---

## 🧠 Models

### 1. SARIMA
- Seasonal ARIMA with weekly seasonality (period=52)
- Auto-selects (p, d, q) via AIC grid search
- One model per state
- Best for stationary series with clear seasonal patterns

### 2. Facebook Prophet
- Handles multiple seasonalities automatically
- US federal holidays built-in
- Multiplicative seasonality mode
- Best for series with strong trend + holiday effects

### 3. XGBoost
- Single global model across all states with state encoding
- Features: lag (1w, 4w, 13w), rolling mean/std (4w, 8w, 13w)
- Calendar features: day-of-week, month, quarter, week-of-year
- Holiday flags, cyclical encoding for month/weekday
- Recursive multi-step forecasting
- Best for non-linear patterns with rich feature sets

### 4. LSTM (Deep Learning)
- Sequence-to-one LSTM (64 → 32 units)
- 12-week lookback window
- Min-Max scaling per state
- Early stopping on validation loss
- Recursive forecasting for multi-step predictions

---

## 🔧 Feature Engineering

| Feature | Description |
|---------|-------------|
| `lag_1w` | Sales 1 week ago |
| `lag_4w` | Sales 4 weeks ago (~1 month) |
| `lag_13w` | Sales 13 weeks ago (~quarter) |
| `rolling_mean_4w/8w/13w` | Rolling average (no leakage, shifted 1) |
| `rolling_std_4w/8w/13w` | Rolling std dev |
| `day_of_week` | Day index (0–6) |
| `month` | Month (1–12) |
| `quarter` | Quarter (1–4) |
| `week_of_year` | ISO week number |
| `month_sin/cos` | Cyclical month encoding |
| `dow_sin/cos` | Cyclical day-of-week encoding |
| `is_holiday` | US federal holiday flag |
| `is_month_start/end` | Month boundary flags |
| `is_quarter_end` | Quarter boundary flag |

---

## 📊 Data

- **Source:** `data/sales_data.xlsx`
- **Columns:** `State`, `Date`, `Total` (sales), `Category`
- **States:** 43 US states
- **Date range:** January 2019 – December 2023
- **Frequency:** Irregular → resampled to weekly (Sunday)
- **Missing dates:** Filled via time interpolation

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## 🗂 Train/Validation Split

Uses strict time-based splitting to prevent data leakage:
- **Training:** All data up to 8 weeks before the last date
- **Validation:** Last 8 weeks of data
- No random shuffling — order is preserved

---

## 📂 Output Files

After training:
- `outputs/8week_forecasts.csv` — All state forecasts
- `saved_models/` — Serialized model files
- `plots/model_comparison.png` — RMSE comparison chart
- `plots/sample_forecasts.png` — Actual vs predicted plots
- `training.log` — Full training log

---

## 🛠 Customization

**Change forecast horizon:**
```python
# In train.py or via API
forecasts = selector.predict_all_states(steps=12)  # 12 weeks
```

**Add a new state's data:**
Update `data/sales_data.xlsx` and re-run `python train.py`.

**Retrain via API:**
```bash
curl -X POST http://localhost:8000/retrain \
  -H "Content-Type: application/json" \
  -d '{"data_path": "data/sales_data.xlsx"}'
```
