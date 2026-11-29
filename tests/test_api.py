"""
Tests for the FastAPI prediction API.

What we test:
  - Health check returns "ok"
  - Prediction endpoint returns valid probability and classification
  - Model info endpoint returns feature list
  - Invalid input is rejected (negative values, missing fields)
  - Prediction works when model is loaded
  - 503 error when no model is available

Why test APIs?
  APIs are the interface between your ML model and the outside world.
  If the API silently returns wrong data types or crashes on edge cases,
  users lose trust. FastAPI's TestClient lets us test endpoints without
  starting a real server — fast and reliable.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from github_pulse.api import PredictionRequest, app
from github_pulse.features import FEATURE_COLUMNS


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


def _sample_features() -> dict:
    """Helper: create a valid request body with all 22 features."""
    return {
        "total_events_7d": 150,
        "stars_7d": 45,
        "forks_7d": 12,
        "pushes_7d": 30,
        "prs_7d": 15,
        "issues_7d": 10,
        "comments_7d": 25,
        "unique_actors_7d": 20,
        "total_commits_7d": 60,
        "active_days_7d": 7,
        "total_events_28d": 400,
        "stars_28d": 100,
        "forks_28d": 30,
        "pushes_28d": 100,
        "prs_28d": 50,
        "issues_28d": 40,
        "comments_28d": 80,
        "unique_actors_28d": 50,
        "total_commits_28d": 200,
        "active_days_28d": 25,
        "star_acceleration": 1.8,
        "event_acceleration": 1.5,
    }


# ---- Health check ----

class TestHealthCheck:
    def test_returns_ok(self, client):
        """Health endpoint should return status ok."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_reports_model_status(self, client):
        """Health response should include model_loaded field."""
        response = client.get("/health")
        data = response.json()
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)


# ---- Prediction endpoint ----

class TestPredict:
    @patch("github_pulse.api.get_model")
    def test_returns_prediction(self, mock_get_model, client):
        """Predict endpoint should return probability and classification."""
        # Mock a model that returns a probability
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
        mock_get_model.return_value = mock_model

        response = client.post("/predict", json=_sample_features())
        assert response.status_code == 200

        data = response.json()
        assert "breakout_probability" in data
        assert "prediction" in data
        assert "threshold" in data

    @patch("github_pulse.api.get_model")
    def test_breakout_classification(self, mock_get_model, client):
        """Probability >= 0.5 should classify as 'breakout'."""
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])
        mock_get_model.return_value = mock_model

        response = client.post("/predict", json=_sample_features())
        data = response.json()
        assert data["prediction"] == "breakout"
        assert data["breakout_probability"] == 0.8

    @patch("github_pulse.api.get_model")
    def test_stable_classification(self, mock_get_model, client):
        """Probability < 0.5 should classify as 'stable'."""
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.7, 0.3]])
        mock_get_model.return_value = mock_model

        response = client.post("/predict", json=_sample_features())
        data = response.json()
        assert data["prediction"] == "stable"
        assert data["breakout_probability"] == 0.3

    @patch("github_pulse.api.get_model")
    def test_no_model_returns_503(self, mock_get_model, client):
        """Should return 503 when no model is loaded."""
        mock_get_model.side_effect = FileNotFoundError("No model")

        response = client.post("/predict", json=_sample_features())
        assert response.status_code == 503

    def test_negative_values_rejected(self, client):
        """Negative feature values should be rejected by Pydantic."""
        features = _sample_features()
        features["stars_7d"] = -5  # Invalid!

        response = client.post("/predict", json=features)
        assert response.status_code == 422  # Validation error

    def test_missing_fields_rejected(self, client):
        """Request with missing features should be rejected."""
        response = client.post("/predict", json={"stars_7d": 10})
        assert response.status_code == 422


# ---- Model info ----

class TestModelInfo:
    def test_returns_feature_list(self, client):
        """Model info should return all feature names."""
        response = client.get("/model/info")
        assert response.status_code == 200

        data = response.json()
        assert data["model_type"] == "XGBoost (binary classifier)"
        assert data["feature_count"] == len(FEATURE_COLUMNS)
        assert data["features"] == FEATURE_COLUMNS

    def test_returns_model_path(self, client):
        """Model info should include the model file path."""
        response = client.get("/model/info")
        data = response.json()
        assert "model_path" in data
        assert "breakout_model.json" in data["model_path"]


# ---- Request validation ----

class TestPredictionRequest:
    def test_valid_request_accepted(self):
        """A valid request with all features should be accepted."""
        request = PredictionRequest(**_sample_features())
        assert request.stars_7d == 45

    def test_active_days_max_enforced(self):
        """active_days_7d should not exceed 7."""
        features = _sample_features()
        features["active_days_7d"] = 10  # Max is 7
        with pytest.raises(Exception):
            PredictionRequest(**features)
