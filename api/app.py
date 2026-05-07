"""
FastAPI REST API for Sales Forecasting.
Endpoints:
  GET  /health              — health check
  GET  /states              — list all available states
  GET  /forecast/{state}   — 8-week forecast for a state
  POST /forecast/batch      — batch forecast for multiple states
  GET  /models/summary      — model selection summary
  GET  /models/best         — best model per state
  POST /retrain             — trigger model retraining
"""

import os
import sys
import logging
import json
from typing import List, Optional
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────

class ForecastResponse(BaseModel):
    state: str
    best_model: str
    forecast_horizon_weeks: int
    generated_at: str
    forecasts: List[dict]   # [{week, date, predicted_sales}]


class BatchForecastRequest(BaseModel):
    states: List[str] = Field(..., description="List of state names")
    weeks: int = Field(8, ge=1, le=26, description="Forecast horizon in weeks")


class BatchForecastResponse(BaseModel):
    generated_at: str
    results: List[ForecastResponse]


class RetrainRequest(BaseModel):
    data_path: Optional[str] = Field("data/sales_data.xlsx", description="Path to training data")


class ModelSummaryItem(BaseModel):
    state: str
    best_model: str
    val_mae: Optional[float]
    val_rmse: Optional[float]
    val_mape: Optional[float]


# ─────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────

app = FastAPI(
    title="Sales Forecasting API",
    description="""
    **End-to-End Sales Forecasting System**
    
    Forecasts weekly sales for US states using an ensemble of:
    - SARIMA (seasonal ARIMA)
    - Facebook Prophet
    - XGBoost with lag/rolling features
    - LSTM deep learning
    
    The API automatically selects the best model per state based on validation RMSE.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Global model selector (loaded once at startup)
selector = None
all_states = []


def load_selector():
    """Load trained models from disk."""
    global selector, all_states
    from models.model_selector import ModelSelector

    save_dir = os.environ.get("MODEL_DIR", "saved_models")

    if os.path.exists(os.path.join(save_dir, "selector_meta.json")):
        logger.info(f"Loading models from {save_dir}...")
        sel = ModelSelector()
        sel.load(save_dir)
        selector = sel
        all_states = sel.all_states
        logger.info(f"Loaded models for {len(all_states)} states.")
    else:
        logger.warning(
            f"No saved models found at '{save_dir}'. "
            "Run train.py first, or POST /retrain to train."
        )


@app.on_event("startup")
async def startup_event():
    load_selector()


# ─────────────────────────────────────────
# Helper
# ─────────────────────────────────────────

def _build_forecast_response(state: str, steps: int) -> ForecastResponse:
    if selector is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run train.py or POST /retrain first."
        )
    if state not in selector.all_states:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. GET /states for available states."
        )

    preds = selector.predict_best(state, steps=steps)
    best_model = selector.get_model_for_state(state)

    # Build date range starting from next week
    # Use the most recent training date if available
    start_date = datetime.today()
    forecasts = []
    for i, pred in enumerate(preds, 1):
        week_date = start_date + timedelta(weeks=i)
        forecasts.append({
            "week": i,
            "date": week_date.strftime("%Y-%m-%d"),
            "predicted_sales": round(float(pred), 2) if not np.isnan(pred) else None,
        })

    return ForecastResponse(
        state=state,
        best_model=best_model,
        forecast_horizon_weeks=steps,
        generated_at=datetime.utcnow().isoformat() + "Z",
        forecasts=forecasts,
    )


# ─────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "models_loaded": selector is not None,
        "states_available": len(all_states),
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/states", tags=["Data"])
def get_states():
    """Return list of all available states."""
    if not all_states:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    return {"states": sorted(all_states), "count": len(all_states)}


@app.get("/forecast/{state}", response_model=ForecastResponse, tags=["Forecast"])
def get_forecast(state: str, weeks: int = 8):
    """
    Get 8-week sales forecast for a single state.
    
    - **state**: US state name (e.g., California, Texas)
    - **weeks**: Number of weeks to forecast (1–26, default 8)
    """
    if weeks < 1 or weeks > 26:
        raise HTTPException(status_code=400, detail="weeks must be between 1 and 26")
    return _build_forecast_response(state, weeks)


@app.post("/forecast/batch", response_model=BatchForecastResponse, tags=["Forecast"])
def batch_forecast(request: BatchForecastRequest):
    """
    Get forecasts for multiple states at once.
    
    - **states**: List of state names
    - **weeks**: Number of weeks to forecast (default 8)
    """
    results = []
    errors = []
    for state in request.states:
        try:
            results.append(_build_forecast_response(state, request.weeks))
        except HTTPException as e:
            errors.append({"state": state, "error": e.detail})

    return BatchForecastResponse(
        generated_at=datetime.utcnow().isoformat() + "Z",
        results=results,
    )


@app.get("/forecast/all/states", tags=["Forecast"])
def forecast_all_states(weeks: int = 8):
    """
    Generate forecasts for ALL available states.
    Returns a flat list of records suitable for export.
    """
    if selector is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    df = selector.predict_all_states(steps=weeks)
    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "total_records": len(df),
        "data": df.to_dict(orient="records"),
    }


@app.get("/models/summary", tags=["Models"])
def model_summary():
    """Validation metrics and best model selection per state."""
    if selector is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    summary = selector.summary()
    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "summary": summary.to_dict(orient="records"),
    }


@app.get("/models/best", tags=["Models"])
def best_models():
    """Return the best model chosen per state."""
    if selector is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    return {
        "best_models": selector.best_models,
        "model_counts": pd.Series(selector.best_models).value_counts().to_dict(),
    }


@app.post("/retrain", tags=["System"])
def retrain(request: RetrainRequest, background_tasks: BackgroundTasks):
    """
    Trigger retraining in the background.
    Returns immediately — retraining runs asynchronously.
    """
    def _retrain():
        global selector, all_states
        from train import main
        logger.info(f"Retraining started with data={request.data_path}")
        sel, _ = main(data_path=request.data_path)
        selector = sel
        all_states = sel.all_states
        logger.info("Retraining complete.")

    background_tasks.add_task(_retrain)
    return {
        "message": "Retraining started in background.",
        "data_path": request.data_path,
        "check": "GET /health to see when models are ready.",
    }
