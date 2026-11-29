"""
FastAPI prediction API for the GitHub Pulse breakout model.

What this module does:
  Serves the trained XGBoost model as a REST API. Send it a repo's
  features, and it returns a breakout probability.

  This is what turns a Jupyter notebook model into a PRODUCTION system.
  In a real company, this API would be deployed on AWS ECS, Google Cloud
  Run, or Kubernetes, handling thousands of requests per second.

Why FastAPI?
  1. It's the most popular Python framework for ML serving (beats Flask)
  2. Automatic API docs at /docs (Swagger UI)
  3. Built-in request validation with Pydantic
  4. Async support for high throughput
  5. Used by Netflix, Uber, Microsoft for ML APIs

How it works:
  1. On startup, loads the trained model from disk
  2. POST /predict — takes repo features, returns breakout probability
  3. GET /health — returns "ok" (used by load balancers to check if the
     service is alive)
  4. GET /model/info — returns model metadata (feature list, version)

How to run:
  uvicorn github_pulse.api:app --host 0.0.0.0 --port 8000
  Then visit http://localhost:8000/docs for the interactive API docs.
"""

import logging
from pathlib import Path

import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from github_pulse.config import PROJECT_ROOT
from github_pulse.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="GitHub Pulse API",
    description="Predict which GitHub repos will break out (get a big activity spike)",
    version="0.1.0",
)

# Global model reference (loaded on startup)
_model: xgb.XGBClassifier | None = None
MODEL_PATH = PROJECT_ROOT / "models" / "breakout_model.json"


# ---------------------------------------------------------------------------
# Request/Response schemas (Pydantic models)
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """
    Input features for a breakout prediction.

    What is Pydantic?
      A library that validates data automatically. If someone sends a
      request with a negative star count or a missing field, Pydantic
      rejects it with a clear error message — before it reaches your
      model. This prevents crashes and bad predictions.
    """
    total_events_7d: float = Field(ge=0, description="Total events in last 7 days")
    stars_7d: float = Field(ge=0, description="Stars received in last 7 days")
    forks_7d: float = Field(ge=0, description="Forks in last 7 days")
    pushes_7d: float = Field(ge=0, description="Push events in last 7 days")
    prs_7d: float = Field(ge=0, description="Pull requests in last 7 days")
    issues_7d: float = Field(ge=0, description="Issues opened in last 7 days")
    comments_7d: float = Field(ge=0, description="Comments in last 7 days")
    unique_actors_7d: float = Field(ge=0, description="Unique contributors in last 7 days")
    total_commits_7d: float = Field(ge=0, description="Total commits in last 7 days")
    active_days_7d: float = Field(ge=0, le=7, description="Days with activity in last 7")

    total_events_28d: float = Field(ge=0, description="Total events in last 28 days")
    stars_28d: float = Field(ge=0, description="Stars received in last 28 days")
    forks_28d: float = Field(ge=0, description="Forks in last 28 days")
    pushes_28d: float = Field(ge=0, description="Push events in last 28 days")
    prs_28d: float = Field(ge=0, description="Pull requests in last 28 days")
    issues_28d: float = Field(ge=0, description="Issues opened in last 28 days")
    comments_28d: float = Field(ge=0, description="Comments in last 28 days")
    unique_actors_28d: float = Field(ge=0, description="Unique contributors in last 28 days")
    total_commits_28d: float = Field(ge=0, description="Total commits in last 28 days")
    active_days_28d: float = Field(ge=0, le=28, description="Days with activity in last 28")

    star_acceleration: float = Field(ge=0, description="7d star rate / 28d star rate")
    event_acceleration: float = Field(ge=0, description="7d event rate / 28d event rate")

    model_config = ConfigDict(json_schema_extra={
        "example": {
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
        })


class PredictionResponse(BaseModel):
    """Response with breakout prediction."""
    breakout_probability: float = Field(
        description="Probability of breakout (0.0 to 1.0)"
    )
    prediction: str = Field(
        description="'breakout' or 'stable'"
    )
    threshold: float = Field(
        default=0.5,
        description="Probability threshold used for classification"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Model metadata response."""
    model_type: str
    feature_count: int
    features: list[str]
    model_path: str


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: Path | str | None = None) -> xgb.XGBClassifier:
    """
    Load the trained model from disk.

    Args:
        model_path: Path to the saved model .json file.

    Returns:
        Loaded XGBClassifier ready for predictions.
    """
    path = Path(model_path or MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}")

    model = xgb.XGBClassifier()
    model.load_model(str(path))
    logger.info("Model loaded from %s", path)
    return model


def get_model() -> xgb.XGBClassifier:
    """Get the loaded model, loading it on first call."""
    global _model
    if _model is None:
        _model = load_model()
    return _model


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint.

    Why health checks?
      Load balancers (AWS ALB, Kubernetes) call this endpoint every few
      seconds to check if your service is alive. If it returns an error,
      the load balancer stops sending traffic and restarts the container.
    """
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict whether a repo will break out.

    Takes 22 features describing a repo's recent activity and returns
    a breakout probability. A probability > 0.5 means the model thinks
    the repo will break out in the next 7 days.

    How it works:
      1. Pydantic validates the request (no negatives, correct types)
      2. Features are ordered to match what the model expects
      3. XGBoost returns a probability
      4. We classify as "breakout" if probability > 0.5
    """
    try:
        model = get_model()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model first with train.py",
        )

    # Convert request to feature array in the correct order
    import pandas as pd

    features = [getattr(request, col) for col in FEATURE_COLUMNS]
    feature_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    # Get prediction probability
    probability = float(model.predict_proba(feature_df)[0, 1])
    prediction = "breakout" if probability >= 0.5 else "stable"

    return PredictionResponse(
        breakout_probability=round(probability, 4),
        prediction=prediction,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    """
    Return model metadata.

    Why expose model info?
      In production, you need to know WHICH model is serving predictions.
      This helps with debugging ("we're using model v3, not v4") and
      compliance (some industries require model versioning documentation).
    """
    return ModelInfoResponse(
        model_type="XGBoost (binary classifier)",
        feature_count=len(FEATURE_COLUMNS),
        features=FEATURE_COLUMNS,
        model_path=str(MODEL_PATH),
    )
