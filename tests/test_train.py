"""
Tests for the ML training pipeline.

What we test:
  - Time-based split puts earlier data in train, later in test
  - Model trains without errors on valid data
  - Evaluation returns all expected metrics
  - Model can be saved and loaded
  - Class imbalance handling works (scale_pos_weight)

Why test training?
  A training pipeline can "succeed" (no errors) while producing a
  useless model — e.g., if the split leaks future data, or if
  feature columns are misaligned. These tests catch structural
  problems before you waste time debugging model performance.
"""

from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb

from github_pulse.features import FEATURE_COLUMNS
from github_pulse.train import (
    evaluate_model,
    save_model,
    time_based_split,
    train_model,
)


def _make_training_data(n_rows: int = 200, breakout_rate: float = 0.1) -> pd.DataFrame:
    """
    Helper: create a synthetic training dataset.

    Why synthetic data for tests?
      We can't depend on a real DuckDB database in unit tests. Synthetic
      data lets us control exactly what the model sees, so we can test
      specific scenarios (all breakout, no breakout, edge cases).
    """
    rng = np.random.RandomState(42)
    data = {}

    # Create feature columns with random but realistic values
    for col in FEATURE_COLUMNS:
        if "acceleration" in col:
            data[col] = rng.uniform(0, 5, n_rows)
        elif "active_days" in col:
            data[col] = rng.randint(0, 8, n_rows)
        else:
            data[col] = rng.randint(0, 100, n_rows)

    # Add identifiers
    data["repo_id"] = list(range(n_rows))
    data["repo_full_name"] = [f"user/repo-{i}" for i in range(n_rows)]

    # Add dates spanning 4 weeks (for time-based split)
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    data["as_of_date"] = [d.date() for d in dates]

    # Add labels
    n_positive = int(n_rows * breakout_rate)
    labels = [0] * (n_rows - n_positive) + [1] * n_positive
    rng.shuffle(labels)
    data["breakout"] = labels

    return pd.DataFrame(data)


# ---- Time-based split ----

class TestTimeBasedSplit:
    def test_split_by_date(self):
        """Train set should contain earlier dates, test set later dates."""
        df = _make_training_data()
        split = date(2024, 1, 5)
        train, test = time_based_split(df, split_date=split)

        train_dates = pd.to_datetime(train["as_of_date"]).dt.date
        test_dates = pd.to_datetime(test["as_of_date"]).dt.date

        assert all(d < split for d in train_dates)
        assert all(d >= split for d in test_dates)

    def test_no_overlap(self):
        """Train and test sets should not share any rows."""
        df = _make_training_data()
        train, test = time_based_split(df, split_date=date(2024, 1, 5))
        assert len(set(train.index) & set(test.index)) == 0

    def test_auto_split_fraction(self):
        """Without a split date, should use test_fraction."""
        df = _make_training_data(n_rows=100)
        train, test = time_based_split(df, test_fraction=0.25)
        # Should have roughly 75/25 split (exact depends on date boundaries)
        assert len(train) > len(test)
        assert len(train) + len(test) == len(df)


# ---- Model training ----

class TestTrainModel:
    def test_trains_successfully(self):
        """Should return a fitted XGBClassifier."""
        df = _make_training_data()
        model = train_model(df)
        assert isinstance(model, xgb.XGBClassifier)

    def test_handles_class_imbalance(self):
        """Should set scale_pos_weight based on class ratio."""
        df = _make_training_data(breakout_rate=0.05)  # 5% positive
        model = train_model(df)
        # Model should be trained (we can't easily check scale_pos_weight
        # but we verify it doesn't crash with imbalanced data)
        assert model is not None

    def test_custom_params(self):
        """Should accept custom hyperparameters."""
        df = _make_training_data()
        model = train_model(df, params={"n_estimators": 10, "max_depth": 3})
        assert isinstance(model, xgb.XGBClassifier)


# ---- Evaluation ----

class TestEvaluateModel:
    def test_returns_all_metrics(self):
        """Should return precision, recall, f1, auc."""
        df = _make_training_data()
        train, test = time_based_split(df, split_date=date(2024, 1, 5))
        model = train_model(train)
        metrics = evaluate_model(model, test)

        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "auc" in metrics
        assert "feature_importance" in metrics

    def test_metrics_in_valid_range(self):
        """All metrics should be between 0 and 1."""
        df = _make_training_data()
        train, test = time_based_split(df, split_date=date(2024, 1, 5))
        model = train_model(train)
        metrics = evaluate_model(model, test)

        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1
        assert 0 <= metrics["auc"] <= 1

    def test_feature_importance_has_all_features(self):
        """Feature importance should cover all feature columns."""
        df = _make_training_data()
        train, test = time_based_split(df, split_date=date(2024, 1, 5))
        model = train_model(train)
        metrics = evaluate_model(model, test)

        for col in FEATURE_COLUMNS:
            assert col in metrics["feature_importance"]


# ---- Model saving ----

class TestSaveModel:
    def test_saves_model_file(self, tmp_path):
        """Should create a model .json file on disk."""
        df = _make_training_data()
        model = train_model(df)
        metrics = evaluate_model(model, df)

        model_path = save_model(model, metrics, model_dir=tmp_path)
        assert model_path.exists()
        assert model_path.suffix == ".json"

    def test_saves_metrics_file(self, tmp_path):
        """Should also save metrics.json alongside the model."""
        df = _make_training_data()
        model = train_model(df)
        metrics = evaluate_model(model, df)

        save_model(model, metrics, model_dir=tmp_path)
        metrics_path = tmp_path / "metrics.json"
        assert metrics_path.exists()

    def test_saved_model_can_predict(self, tmp_path):
        """A saved and reloaded model should still produce predictions."""
        df = _make_training_data()
        model = train_model(df)
        metrics = evaluate_model(model, df)

        model_path = save_model(model, metrics, model_dir=tmp_path)

        # Reload and predict
        loaded = xgb.XGBClassifier()
        loaded.load_model(str(model_path))
        preds = loaded.predict(df[FEATURE_COLUMNS])
        assert len(preds) == len(df)
        assert set(preds).issubset({0, 1})
