"""
Training pipeline for the GitHub Pulse breakout prediction model.

What this module does:
  Trains an XGBoost classifier to predict which repos will "break out"
  (get a big spike in stars) in the next 7 days. It handles the full
  ML workflow: load features → split data → train → evaluate → save.

Why XGBoost?
  XGBoost is the most popular algorithm for TABULAR data (rows and columns,
  like our repo features). It wins most Kaggle competitions on structured
  data. It's what companies like Uber, Airbnb, and JPMorgan use for
  fraud detection, churn prediction, and recommendation systems.

  Deep learning (neural networks) is better for images, text, and audio.
  For tabular data with 22 features, XGBoost is faster, more interpretable,
  and usually more accurate.

Why MLflow?
  MLflow tracks your experiments — every time you train a model, it logs:
  - Parameters (learning rate, number of trees, etc.)
  - Metrics (precision, recall, F1 score, AUC)
  - The model file itself
  - Feature importance plots

  This means you can compare 50 experiments and see which one worked best.
  In production, MLflow also serves as the MODEL REGISTRY — the system
  that knows which model version is deployed.

  Interviewers ask: "How do you track experiments?" MLflow is the answer.

How it works:
  1. Build training dataset from features.py
  2. Time-based train/test split (NOT random — explained below)
  3. Train XGBoost with class imbalance handling
  4. Evaluate with precision, recall, F1, AUC
  5. Log everything to MLflow
  6. Save the model for serving
"""

import json
import logging
from datetime import date
from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from github_pulse.config import PROJECT_ROOT
from github_pulse.features import FEATURE_COLUMNS, build_training_dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_DIR = PROJECT_ROOT / "models"
MLFLOW_TRACKING_DIR = PROJECT_ROOT / "mlruns"

# Default XGBoost hyperparameters (good starting point for tabular data)
DEFAULT_PARAMS = {
    "objective": "binary:logistic",   # Binary classification (breakout or not)
    "eval_metric": "logloss",         # Log loss for evaluation
    "max_depth": 6,                   # Tree depth (deeper = more complex)
    "learning_rate": 0.1,             # Step size (smaller = more careful)
    "n_estimators": 100,              # Number of trees
    "subsample": 0.8,                 # Use 80% of data per tree (reduces overfitting)
    "colsample_bytree": 0.8,          # Use 80% of features per tree
    "min_child_weight": 5,            # Minimum samples in a leaf
    "random_state": 42,               # Reproducibility
}


# ---------------------------------------------------------------------------
# Training functions
# ---------------------------------------------------------------------------

def time_based_split(
    df: pd.DataFrame,
    split_date: date | None = None,
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data by TIME, not randomly.

    Why not random split?
      With time-series data, random splitting LEAKS future information.
      If you randomly put a February prediction in the training set and
      a January prediction in the test set, the model "sees the future"
      during training. This gives unrealistically good test scores but
      the model fails in production.

    How time-based split works:
      Sort all data by date. Train on the EARLIER portion, test on the
      LATER portion. This simulates production: you train on past data
      and predict the future.

    Args:
        df: Training dataset with 'as_of_date' column.
        split_date: Date to split on. If None, uses test_fraction.
        test_fraction: Fraction of dates to use for testing (default 25%).

    Returns:
        (train_df, test_df) tuple.
    """
    df = df.copy()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.date

    if split_date is None:
        dates = sorted(df["as_of_date"].unique())
        split_idx = int(len(dates) * (1 - test_fraction))
        split_date = dates[split_idx]

    train = df[df["as_of_date"] < split_date]
    test = df[df["as_of_date"] >= split_date]

    logger.info(
        "Split: train=%d rows (before %s), test=%d rows (from %s onward)",
        len(train), split_date, len(test), split_date,
    )
    return train, test


def train_model(
    train_df: pd.DataFrame,
    params: dict | None = None,
) -> xgb.XGBClassifier:
    """
    Train an XGBoost classifier on the training data.

    What is scale_pos_weight?
      Most repos DON'T break out — maybe 5% do. This is called CLASS
      IMBALANCE. Without handling it, the model just predicts "no breakout"
      for everything and gets 95% accuracy (but 0% recall on breakouts).

      scale_pos_weight tells XGBoost to pay MORE attention to the rare
      class (breakout=1). We set it to the ratio of negatives to positives.

    Args:
        train_df: Training data with FEATURE_COLUMNS + 'breakout' column.
        params: XGBoost parameters. Uses DEFAULT_PARAMS if None.

    Returns:
        Trained XGBClassifier.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["breakout"]

    # Handle class imbalance
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    if n_pos > 0:
        params["scale_pos_weight"] = n_neg / n_pos
        logger.info(
            "Class balance: %d positive, %d negative (ratio %.1f:1)",
            n_pos, n_neg, n_neg / n_pos,
        )
    else:
        logger.warning("No positive examples in training data!")
        params["scale_pos_weight"] = 1

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    logger.info("Model trained with %d trees", params["n_estimators"])
    return model


def evaluate_model(
    model: xgb.XGBClassifier,
    test_df: pd.DataFrame,
) -> dict:
    """
    Evaluate the model on test data.

    Why these metrics?
      - Precision: "Of repos I predicted as breakout, how many actually were?"
        High precision = fewer false alarms.
      - Recall: "Of repos that actually broke out, how many did I catch?"
        High recall = fewer missed breakouts.
      - F1: Harmonic mean of precision and recall (single balanced score).
      - AUC: How well the model ranks breakout repos above non-breakout ones.
        0.5 = random, 1.0 = perfect. AUC >= 0.7 is decent for this task.

    Args:
        model: Trained XGBClassifier.
        test_df: Test data with FEATURE_COLUMNS + 'breakout' column.

    Returns:
        Dict with precision, recall, f1, auc, and feature importance.
    """
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["breakout"]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_size": len(y_test),
        "test_positive_rate": float(y_test.mean()) if len(y_test) > 0 else 0,
        "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) > 0 else 0,
    }

    # AUC needs both classes present
    if y_test.nunique() > 1:
        metrics["auc"] = float(roc_auc_score(y_test, y_prob))
    else:
        metrics["auc"] = 0.0
        logger.warning("Only one class in test set — AUC set to 0")

    # Feature importance (which features matter most)
    importance = {k: float(v) for k, v in zip(FEATURE_COLUMNS, model.feature_importances_)}
    metrics["feature_importance"] = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)
    )

    # Log classification report
    report = classification_report(y_test, y_pred, zero_division=0)
    logger.info("Classification Report:\n%s", report)
    logger.info("AUC: %.4f", metrics["auc"])

    return metrics


def save_model(
    model: xgb.XGBClassifier,
    metrics: dict,
    model_dir: Path | None = None,
) -> Path:
    """
    Save the trained model and its metrics to disk.

    Args:
        model: Trained XGBClassifier.
        metrics: Evaluation metrics dict.
        model_dir: Directory to save to. Uses MODEL_DIR if None.

    Returns:
        Path to the saved model file.
    """
    model_dir = model_dir or MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "breakout_model.json"
    model.save_model(str(model_path))

    # Save metrics alongside the model
    metrics_path = model_dir / "metrics.json"
    # Remove feature_importance for clean JSON (nested dict)
    metrics_clean = {k: v for k, v in metrics.items() if k != "feature_importance"}
    metrics_path.write_text(json.dumps(metrics_clean, indent=2))

    # Save feature importance separately
    importance_path = model_dir / "feature_importance.json"
    importance_path.write_text(json.dumps(metrics.get("feature_importance", {}), indent=2))

    logger.info("Model saved to %s", model_path)
    return model_path


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(
    db_path: Path | str | None = None,
    params: dict | None = None,
    model_dir: Path | None = None,
    use_mlflow: bool = True,
) -> dict:
    """
    Run the full training pipeline: data → features → train → evaluate → save.

    This is the main entry point. It orchestrates all the steps above
    and optionally logs everything to MLflow for experiment tracking.

    Args:
        db_path: Path to DuckDB database with daily_repo_activity table.
        params: XGBoost hyperparameters (uses defaults if None).
        model_dir: Where to save the model (uses MODEL_DIR if None).
        use_mlflow: Whether to log to MLflow (default True).

    Returns:
        Dict with model path and evaluation metrics.
    """
    params = params or DEFAULT_PARAMS

    # Step 1: Build training dataset
    logger.info("Building training dataset...")
    dataset = build_training_dataset(db_path)

    if dataset.empty:
        logger.error("No training data available")
        return {"error": "No training data available"}

    logger.info(
        "Dataset: %d rows, %.1f%% breakout rate",
        len(dataset), 100 * dataset["breakout"].mean(),
    )

    # Step 2: Time-based split
    train_df, test_df = time_based_split(dataset)

    if train_df.empty or test_df.empty:
        logger.error("Train or test set is empty after split")
        return {"error": "Insufficient data for train/test split"}

    # Step 3-5: Train, evaluate, save (optionally with MLflow tracking)
    if use_mlflow:
        mlflow.set_tracking_uri(str(MLFLOW_TRACKING_DIR))
        mlflow.set_experiment("github-pulse-breakout")

        with mlflow.start_run():
            # Log parameters
            mlflow.log_params(params)
            mlflow.log_param("train_size", len(train_df))
            mlflow.log_param("test_size", len(test_df))
            mlflow.log_param("feature_count", len(FEATURE_COLUMNS))
            mlflow.log_param("breakout_rate_train", f"{train_df['breakout'].mean():.4f}")

            # Train
            model = train_model(train_df, params)

            # Evaluate
            metrics = evaluate_model(model, test_df)

            # Log metrics to MLflow
            mlflow.log_metric("precision", metrics["precision"])
            mlflow.log_metric("recall", metrics["recall"])
            mlflow.log_metric("f1", metrics["f1"])
            mlflow.log_metric("auc", metrics["auc"])

            # Log model to MLflow
            mlflow.xgboost.log_model(model, artifact_path="model")

            # Save locally too
            model_path = save_model(model, metrics, model_dir)

            logger.info("MLflow run logged successfully")
    else:
        model = train_model(train_df, params)
        metrics = evaluate_model(model, test_df)
        model_path = save_model(model, metrics, model_dir)

    return {
        "model_path": str(model_path),
        "metrics": metrics,
        "train_size": len(train_df),
        "test_size": len(test_df),
    }
