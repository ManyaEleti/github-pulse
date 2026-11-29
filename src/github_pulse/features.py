"""
Feature engineering for the GitHub Pulse ML model.

What this module does:
  Takes the daily_repo_activity mart table (from Step 3) and builds ML
  features for each repo. These features describe a repo's recent behavior:
  how many stars it got, how fast it's growing, how many people contribute.

  The model will use these features to predict: "Will this repo break out
  (get a big activity spike) in the next 7 days?"

Why feature engineering matters:
  Raw data (individual events) is too granular for ML. Models need SUMMARIES:
  "this repo got 50 stars in the last 7 days and that's 5x its usual rate."
  Good features are the #1 factor in model performance — more important than
  the choice of algorithm.

  In interviews, feature engineering is a core ML Engineer skill. Interviewers
  ask: "How would you design features for X?" This module shows you can
  turn raw events into predictive signals.

How it works:
  1. Query DuckDB for daily_repo_activity data in a date range
  2. For each repo, compute rolling window features (last 7 days, last 28 days)
  3. Compute the LABEL: did this repo's stars spike ≥ 2x its average?
  4. Return a pandas DataFrame ready for model training

Key ML concepts used here:
  - Rolling windows: "stars in the last 7 days" instead of "stars today"
  - Ratios: "7-day stars / 28-day average" captures growth rate
  - Label definition: choosing what "breakout" means is a design decision
  - Time-based features: day_of_week, is_weekend affect activity patterns
"""

import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from github_pulse.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Where DuckDB reads the mart table from
# (dbt creates this database when it runs; we also support direct Parquet)
DUCKDB_PATH = PROJECT_ROOT / "data" / "github_pulse.duckdb"

# Feature windows
SHORT_WINDOW = 7    # 7-day rolling window for recent activity
LONG_WINDOW = 28    # 28-day rolling window for baseline comparison

# Label definition: a repo "breaks out" if its daily stars in the NEXT 7 days
# are >= this multiplier times its average daily stars in the PREVIOUS 28 days
BREAKOUT_MULTIPLIER = 2.0

# Minimum activity to be considered (repos with < this many events in 28 days
# are too small to predict — they're just noise)
MIN_EVENTS_28D = 10


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def load_daily_activity(
    db_path: Path | str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """
    Load daily_repo_activity data from DuckDB.

    Args:
        db_path: Path to DuckDB database file. If None, uses default.
        start_date: Earliest date to include (inclusive).
        end_date: Latest date to include (inclusive).

    Returns:
        DataFrame with columns from the daily_repo_activity mart.

    Why DuckDB?
      DuckDB is an in-process analytical database. Unlike PostgreSQL or
      MySQL, it doesn't need a server — it reads directly from files.
      Perfect for a portfolio project: no cloud costs, runs anywhere.
    """
    db = str(db_path or DUCKDB_PATH)
    con = duckdb.connect(db, read_only=True)

    query = "SELECT * FROM daily_repo_activity"
    conditions = []
    params = []

    if start_date:
        conditions.append("event_date >= ?")
        params.append(str(start_date))
    if end_date:
        conditions.append("event_date <= ?")
        params.append(str(end_date))

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY repo_id, event_date"

    try:
        df = con.execute(query, params).fetchdf()
    finally:
        con.close()

    logger.info("Loaded %d daily activity rows from %s", len(df), db)
    return df


def compute_repo_features(
    daily_df: pd.DataFrame,
    as_of_date: date,
) -> pd.DataFrame:
    """
    Compute ML features for every repo as of a given date.

    This is the core feature engineering function. For each repo, it looks
    at the PAST activity (before as_of_date) and computes summary statistics.

    Args:
        daily_df: DataFrame from load_daily_activity() with columns like
                  event_date, repo_id, star_count, fork_count, etc.
        as_of_date: The "prediction date" — features use only data BEFORE this.

    Returns:
        DataFrame with one row per repo and these feature columns:
          - stars_7d, forks_7d, pushes_7d, prs_7d, issues_7d
          - stars_28d, forks_28d, pushes_28d, prs_28d, issues_28d
          - unique_actors_7d, unique_actors_28d
          - total_events_7d, total_events_28d
          - star_acceleration (7d rate / 28d rate — are stars speeding up?)
          - event_acceleration (same for total events)
          - active_days_7d, active_days_28d (how many days had any event)
          - repo_id, repo_full_name (identifiers)

    Why as_of_date?
      In real ML, you can ONLY use data from the past to make predictions.
      If you accidentally use future data (data leakage), your model looks
      great in training but fails in production. as_of_date enforces this:
      all features use data strictly BEFORE this date.
    """
    df = daily_df.copy()

    if df.empty:
        logger.warning("No data provided to compute_repo_features")
        return pd.DataFrame()

    # Ensure event_date is a proper date type for comparison
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.date

    # Define windows
    short_start = as_of_date - timedelta(days=SHORT_WINDOW)
    long_start = as_of_date - timedelta(days=LONG_WINDOW)

    # Filter to the long window (28 days before as_of_date)
    # STRICTLY before as_of_date — no data leakage!
    mask_long = (df["event_date"] >= long_start) & (df["event_date"] < as_of_date)
    mask_short = (df["event_date"] >= short_start) & (df["event_date"] < as_of_date)

    df_long = df[mask_long]
    df_short = df[mask_short]

    if df_long.empty:
        logger.warning("No data in 28-day window before %s", as_of_date)
        return pd.DataFrame()

    # Aggregate per repo — short window (7 days)
    short_agg = _aggregate_window(df_short, suffix="7d")

    # Aggregate per repo — long window (28 days)
    long_agg = _aggregate_window(df_long, suffix="28d")

    # Merge short and long features
    features = long_agg.merge(short_agg, on=["repo_id", "repo_full_name"], how="left")

    # Fill NaN (repo had activity in 28d but not in last 7d)
    num_cols = features.select_dtypes(include="number").columns
    features[num_cols] = features[num_cols].fillna(0)

    # Compute acceleration features (is activity speeding up or slowing down?)
    features["star_acceleration"] = _safe_ratio(
        features["stars_7d"] / SHORT_WINDOW,
        features["stars_28d"] / LONG_WINDOW,
    )
    features["event_acceleration"] = _safe_ratio(
        features["total_events_7d"] / SHORT_WINDOW,
        features["total_events_28d"] / LONG_WINDOW,
    )

    # Filter out repos with too little activity (noise)
    features = features[features["total_events_28d"] >= MIN_EVENTS_28D].copy()

    features["as_of_date"] = as_of_date

    logger.info(
        "Computed features for %d repos as of %s",
        len(features), as_of_date,
    )
    return features


def compute_labels(
    daily_df: pd.DataFrame,
    as_of_date: date,
    features_df: pd.DataFrame,
) -> pd.Series:
    """
    Compute the breakout label for each repo.

    A repo "breaks out" if its average daily stars in the NEXT 7 days
    is >= BREAKOUT_MULTIPLIER times its average daily stars in the
    PREVIOUS 28 days.

    Args:
        daily_df: Full daily activity data (needs future data for labels).
        as_of_date: The prediction date.
        features_df: The features DataFrame (to get repo list and 28d baseline).

    Returns:
        Series of 0/1 labels aligned with features_df index.

    Why delayed labels?
      This is a REAL ML problem: you can't know if a repo "broke out" until
      7 days later. In production, you'd need to wait for labels before you
      can evaluate your model. This is called "delayed feedback" and it's
      a common interview question for ML Engineer roles.
    """
    df = daily_df.copy()
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.date

    # Look AHEAD: next 7 days after as_of_date
    future_start = as_of_date
    future_end = as_of_date + timedelta(days=SHORT_WINDOW)
    mask_future = (df["event_date"] >= future_start) & (df["event_date"] < future_end)
    df_future = df[mask_future]

    # Compute average daily stars in the future window
    future_stars = (
        df_future.groupby("repo_id")["star_count"]
        .sum()
        .rename("future_stars_7d")
    )

    # Merge with features to get baseline
    label_df = features_df[["repo_id", "stars_28d"]].copy()
    label_df = label_df.merge(future_stars, on="repo_id", how="left")
    label_df["future_stars_7d"] = label_df["future_stars_7d"].fillna(0)

    # Baseline: average daily stars over past 28 days
    label_df["baseline_daily_stars"] = label_df["stars_28d"] / LONG_WINDOW

    # Breakout = future daily rate >= BREAKOUT_MULTIPLIER * baseline daily rate
    # For repos with zero baseline, any future stars count as breakout
    future_daily = label_df["future_stars_7d"] / SHORT_WINDOW
    baseline = label_df["baseline_daily_stars"]

    label_df["breakout"] = (
        (future_daily >= BREAKOUT_MULTIPLIER * baseline) & (label_df["future_stars_7d"] > 0)
    ).astype(int)

    logger.info(
        "Labels for %s: %d breakout (%.1f%%) / %d total",
        as_of_date,
        label_df["breakout"].sum(),
        100 * label_df["breakout"].mean() if len(label_df) > 0 else 0,
        len(label_df),
    )

    return label_df["breakout"].values


def build_training_dataset(
    db_path: Path | str | None = None,
    prediction_dates: list[date] | None = None,
) -> pd.DataFrame:
    """
    Build a full training dataset across multiple prediction dates.

    Why multiple dates?
      Training on a single day gives too few examples. By computing features
      and labels for MANY dates (e.g., every day in a month), we get a much
      larger dataset. Each date is like a separate "snapshot" of the world.

    Args:
        db_path: Path to DuckDB database file.
        prediction_dates: List of dates to compute features/labels for.
                         If None, uses a sensible default range.

    Returns:
        DataFrame with features + 'breakout' label column, ready for training.
    """
    # Load all daily data at once (more efficient than per-date queries)
    daily_df = load_daily_activity(db_path)

    if daily_df.empty:
        logger.warning("No daily activity data found")
        return pd.DataFrame()

    # If no dates given, use every 7th day in the data range
    # (to avoid overlapping label windows)
    if prediction_dates is None:
        all_dates = sorted(daily_df["event_date"].unique())
        if len(all_dates) < LONG_WINDOW + SHORT_WINDOW:
            logger.warning(
                "Only %d days of data — need at least %d for features + labels",
                len(all_dates), LONG_WINDOW + SHORT_WINDOW,
            )
            return pd.DataFrame()

        # Start after the first 28 days (need history for features)
        # End 7 days before the last day (need future for labels)
        start_idx = LONG_WINDOW
        end_idx = len(all_dates) - SHORT_WINDOW
        prediction_dates = [all_dates[i] for i in range(start_idx, end_idx, SHORT_WINDOW)]

    all_rows = []
    for pred_date in prediction_dates:
        features = compute_repo_features(daily_df, pred_date)
        if features.empty:
            continue

        labels = compute_labels(daily_df, pred_date, features)
        features["breakout"] = labels
        all_rows.append(features)

    if not all_rows:
        return pd.DataFrame()

    dataset = pd.concat(all_rows, ignore_index=True)
    logger.info(
        "Built training dataset: %d rows, %d features, %.1f%% breakout rate",
        len(dataset),
        len(dataset.columns) - 3,  # minus repo_id, repo_full_name, breakout
        100 * dataset["breakout"].mean(),
    )
    return dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aggregate_window(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Aggregate daily stats for a time window, adding a suffix to column names."""
    agg = df.groupby(["repo_id", "repo_full_name"]).agg(
        total_events=("total_events", "sum"),
        stars=("star_count", "sum"),
        forks=("fork_count", "sum"),
        pushes=("push_count", "sum"),
        prs=("pr_count", "sum"),
        issues=("issue_count", "sum"),
        comments=("comment_count", "sum"),
        unique_actors=("unique_actors", "sum"),  # approximate (days overlap)
        total_commits=("total_commits", "sum"),
        active_days=("event_date", "nunique"),
    ).reset_index()

    # Rename with suffix (stars → stars_7d)
    rename = {
        col: f"{col}_{suffix}"
        for col in agg.columns
        if col not in ("repo_id", "repo_full_name")
    }
    agg = agg.rename(columns=rename)
    return agg


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    Compute ratio, returning 0 where denominator is 0.

    Why not just divide?
      Division by zero gives infinity, which breaks ML models.
      A repo with 0 stars in 28 days and 5 stars in 7 days has
      "infinite acceleration" — we cap this at 0 (or the numerator value).
    """
    result = numerator / denominator.replace(0, float("inf"))
    result = result.replace([float("inf"), float("-inf")], 0)
    return result.fillna(0)


# ---------------------------------------------------------------------------
# Feature list (for reference in training and serving)
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "total_events_7d",
    "stars_7d",
    "forks_7d",
    "pushes_7d",
    "prs_7d",
    "issues_7d",
    "comments_7d",
    "unique_actors_7d",
    "total_commits_7d",
    "active_days_7d",
    "total_events_28d",
    "stars_28d",
    "forks_28d",
    "pushes_28d",
    "prs_28d",
    "issues_28d",
    "comments_28d",
    "unique_actors_28d",
    "total_commits_28d",
    "active_days_28d",
    "star_acceleration",
    "event_acceleration",
]
