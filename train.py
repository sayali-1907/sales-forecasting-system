"""
train.py — End-to-end training pipeline.
Usage:
    python train.py
    python train.py --data data/sales_data.xlsx --save_dir saved_models
"""

import argparse
import os
import sys
import logging
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_preprocessor import preprocess, train_val_split
from models.model_selector import ModelSelector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")]
)
logger = logging.getLogger(__name__)


def plot_model_comparison(selector: ModelSelector, save_dir: str):
    """Plot validation RMSE comparison across models."""
    summary = selector.summary()
    os.makedirs("plots", exist_ok=True)

    # Bar chart: best model distribution
    model_counts = summary["Best_Model"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    model_counts.plot(kind="bar", ax=axes[0], color="steelblue", edgecolor="black")
    axes[0].set_title("Best Model Distribution Across States")
    axes[0].set_xlabel("Model")
    axes[0].set_ylabel("Number of States")
    axes[0].tick_params(axis="x", rotation=0)

    # RMSE box plot per model
    rows = []
    for state, mets in selector.val_metrics.items():
        for model, m in mets.items():
            rows.append({"Model": model, "RMSE": m.get("RMSE", float("nan"))})
    met_df = pd.DataFrame(rows)
    met_df_clean = met_df[met_df["RMSE"] < 1e15]  # Filter inf

    if not met_df_clean.empty:
        met_df_clean.boxplot(column="RMSE", by="Model", ax=axes[1])
        axes[1].set_title("Validation RMSE by Model")
        axes[1].set_xlabel("Model")
        axes[1].set_ylabel("RMSE")
        plt.suptitle("")

    plt.tight_layout()
    plt.savefig("plots/model_comparison.png", dpi=150)
    plt.close()
    logger.info("Saved plots/model_comparison.png")


def plot_sample_forecasts(selector: ModelSelector, val_df: pd.DataFrame, n_states: int = 4):
    """Plot actual vs predicted for a sample of states."""
    sample_states = selector.all_states[:n_states]
    fig, axes = plt.subplots(n_states, 1, figsize=(12, 4 * n_states))
    if n_states == 1:
        axes = [axes]

    for ax, state in zip(axes, sample_states):
        state_val = val_df[val_df["State"] == state].sort_values("Date")
        actual = state_val["Total"].values
        steps = len(actual)
        preds = selector.predict_best(state, steps=steps)

        ax.plot(state_val["Date"].values, actual, label="Actual", marker="o", linewidth=2)
        ax.plot(state_val["Date"].values, preds[:steps], label=f"Predicted ({selector.get_model_for_state(state)})",
                marker="x", linestyle="--", linewidth=2)
        ax.set_title(f"{state} — Validation Forecast")
        ax.set_ylabel("Sales")
        ax.legend()
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig("plots/sample_forecasts.png", dpi=150)
    plt.close()
    logger.info("Saved plots/sample_forecasts.png")


def main(data_path: str = "data/sales_data.xlsx", save_dir: str = "saved_models"):
    logger.info("=" * 60)
    logger.info("SALES FORECASTING TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Preprocess
    logger.info("\nStep 1: Preprocessing data...")
    df = preprocess(data_path)

    # 2. Train/val split (last 8 weeks = validation)
    logger.info("\nStep 2: Train/validation split...")
    train_df, val_df = train_val_split(df, val_weeks=8)

    # 3. Fit all models
    logger.info("\nStep 3: Training all models...")
    selector = ModelSelector()
    selector.fit_all(train_df)

    # 4. Evaluate and select best
    logger.info("\nStep 4: Evaluating models...")
    selector.evaluate_all(val_df)

    # 5. Print summary
    summary = selector.summary()
    logger.info("\n" + "=" * 60)
    logger.info("MODEL SELECTION SUMMARY")
    logger.info("=" * 60)
    logger.info("\n" + summary.to_string(index=False))

    # 6. Generate 8-week forecasts
    logger.info("\nStep 5: Generating 8-week forecasts...")
    forecasts = selector.predict_all_states(steps=8)
    os.makedirs("outputs", exist_ok=True)
    forecasts.to_csv("outputs/8week_forecasts.csv", index=False)
    logger.info(f"Forecasts saved to outputs/8week_forecasts.csv")
    logger.info(f"\nSample forecasts:\n{forecasts.head(16).to_string(index=False)}")

    # 7. Plots
    logger.info("\nStep 6: Generating plots...")
    try:
        plot_model_comparison(selector, save_dir)
        plot_sample_forecasts(selector, val_df)
    except Exception as e:
        logger.warning(f"Plotting error (non-critical): {e}")

    # 8. Save models
    logger.info(f"\nStep 7: Saving models to {save_dir}/...")
    selector.save(save_dir)

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info(f"  Forecasts: outputs/8week_forecasts.csv")
    logger.info(f"  Models:    {save_dir}/")
    logger.info(f"  Plots:     plots/")
    logger.info("=" * 60)

    return selector, forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sales forecasting models")
    parser.add_argument("--data", default="data/sales_data.xlsx", help="Path to Excel data")
    parser.add_argument("--save_dir", default="saved_models", help="Directory to save models")
    args = parser.parse_args()
    main(args.data, args.save_dir)
