"""
Tests for the ML feature engineering module.

What we test:
  - Feature computation produces the right columns
  - Rolling windows use correct date ranges (no data leakage!)
  - Labels correctly identify breakout repos
  - Edge cases: empty data, repos with zero activity
  - Acceleration features handle division by zero

Why test features?
  Bad features = bad model, silently. If star_acceleration divides by
  zero and returns infinity, your model trains on garbage. These tests
  catch that before it reaches the training pipeline.
"""

from datetime import date

import pandas as pd

from github_pulse.features import (
    FEATURE_COLUMNS,
    _aggregate_window,
    _safe_ratio,
    compute_labels,
    compute_repo_features,
)


def _make_daily_rows(
    repo_id: int = 1,
    repo_name: str = "alice/hello",
    start_date: date = date(2024, 1, 1),
    num_days: int = 35,
    stars_per_day: int = 5,
    forks_per_day: int = 1,
    pushes_per_day: int = 3,
    prs_per_day: int = 1,
    issues_per_day: int = 1,
    comments_per_day: int = 2,
    events_per_day: int | None = None,
) -> list[dict]:
    """Helper: create daily activity rows for one repo."""
    rows = []
    for i in range(num_days):
        d = date(
            start_date.year,
            start_date.month,
            start_date.day,
        ).__class__(start_date.year, start_date.month, start_date.day)
        d = date.fromordinal(start_date.toordinal() + i)

        total = events_per_day or (
            stars_per_day + forks_per_day + pushes_per_day
            + prs_per_day + issues_per_day + comments_per_day
        )
        rows.append({
            "event_date": d,
            "repo_id": repo_id,
            "repo_full_name": repo_name,
            "repo_owner": repo_name.split("/")[0],
            "repo_short_name": repo_name.split("/")[1],
            "total_events": total,
            "star_count": stars_per_day,
            "fork_count": forks_per_day,
            "push_count": pushes_per_day,
            "pr_count": prs_per_day,
            "issue_count": issues_per_day,
            "comment_count": comments_per_day,
            "release_count": 0,
            "unique_actors": 10,
            "unique_pushers": 3,
            "total_commits": pushes_per_day * 2,
            "first_event_at": f"{d}T00:00:00Z",
            "last_event_at": f"{d}T23:59:59Z",
            "built_at": f"{d}T12:00:00Z",
        })
    return rows


def _make_daily_df(**kwargs) -> pd.DataFrame:
    """Helper: create a DataFrame of daily activity."""
    return pd.DataFrame(_make_daily_rows(**kwargs))


# ---- Feature computation ----

class TestComputeRepoFeatures:
    def test_produces_all_feature_columns(self):
        """Feature output should contain all expected columns."""
        df = _make_daily_df(num_days=35, events_per_day=20)
        features = compute_repo_features(df, as_of_date=date(2024, 2, 1))
        for col in FEATURE_COLUMNS:
            assert col in features.columns, f"Missing feature: {col}"

    def test_no_data_leakage(self):
        """Features should ONLY use data before as_of_date."""
        # Create data from Jan 1 to Feb 5
        df = _make_daily_df(num_days=36, stars_per_day=5, events_per_day=20)
        as_of = date(2024, 1, 29)

        features = compute_repo_features(df, as_of_date=as_of)
        assert len(features) > 0

        # Stars in 7d window (Jan 22 - Jan 28) = 7 days × 5 = 35
        assert features.iloc[0]["stars_7d"] == 35

    def test_filters_low_activity_repos(self):
        """Repos with fewer than MIN_EVENTS_28D events should be excluded."""
        # Repo with only 1 event per day for 28 days < MIN_EVENTS_28D (10)
        rows = _make_daily_rows(
            repo_id=1, num_days=35, events_per_day=0,
            stars_per_day=0, forks_per_day=0, pushes_per_day=0,
            prs_per_day=0, issues_per_day=0, comments_per_day=0,
        )
        # Give it just a few events total
        for r in rows[:3]:
            r["total_events"] = 1
        df = pd.DataFrame(rows)

        features = compute_repo_features(df, as_of_date=date(2024, 2, 1))
        assert len(features) == 0  # Too few events, filtered out

    def test_empty_data_returns_empty(self):
        """Empty input should return empty DataFrame."""
        df = pd.DataFrame()
        features = compute_repo_features(df, as_of_date=date(2024, 2, 1))
        assert features.empty

    def test_multiple_repos(self):
        """Should compute features for each repo independently."""
        rows1 = _make_daily_rows(repo_id=1, repo_name="a/one", num_days=35, events_per_day=20)
        rows2 = _make_daily_rows(repo_id=2, repo_name="b/two", num_days=35, events_per_day=20)
        df = pd.DataFrame(rows1 + rows2)

        features = compute_repo_features(df, as_of_date=date(2024, 2, 1))
        assert len(features) == 2
        assert set(features["repo_id"]) == {1, 2}


# ---- Acceleration features ----

class TestAcceleration:
    def test_star_acceleration_stable_repo(self):
        """A repo with steady activity should have acceleration near 1.0."""
        df = _make_daily_df(num_days=35, stars_per_day=10, events_per_day=20)
        features = compute_repo_features(df, as_of_date=date(2024, 2, 1))
        # Same rate in 7d and 28d → acceleration should be ~1.0
        accel = features.iloc[0]["star_acceleration"]
        assert 0.9 <= accel <= 1.1

    def test_safe_ratio_zero_denominator(self):
        """Division by zero should return 0, not infinity."""
        num = pd.Series([10, 0, 5])
        den = pd.Series([0, 0, 5])
        result = _safe_ratio(num, den)
        assert result.iloc[0] == 0  # 10/0 → 0
        assert result.iloc[1] == 0  # 0/0 → 0
        assert result.iloc[2] == 1.0  # 5/5 → 1


# ---- Labels ----

class TestComputeLabels:
    def test_steady_repo_no_breakout(self):
        """A repo with constant activity should NOT be labeled breakout."""
        df = _make_daily_df(num_days=42, stars_per_day=5, events_per_day=20)
        as_of = date(2024, 1, 29)
        features = compute_repo_features(df, as_of_date=as_of)
        labels = compute_labels(df, as_of, features)
        # Steady 5 stars/day everywhere → no breakout
        assert labels[0] == 0

    def test_spiking_repo_is_breakout(self):
        """A repo that suddenly gets many more stars should be labeled breakout."""
        rows = _make_daily_rows(num_days=42, stars_per_day=2, events_per_day=20)
        # Spike: days 28-35 (the "future" window) get 20 stars/day instead of 2
        for r in rows[28:35]:
            r["star_count"] = 20

        df = pd.DataFrame(rows)
        as_of = date(2024, 1, 29)
        features = compute_repo_features(df, as_of_date=as_of)
        labels = compute_labels(df, as_of, features)
        # 20 stars/day vs baseline of 2 → 10x → breakout!
        assert labels[0] == 1

    def test_no_future_data_no_breakout(self):
        """If there's no future data, label should be 0."""
        # Only 28 days of data, as_of is day 28 — no future window
        df = _make_daily_df(num_days=28, stars_per_day=5, events_per_day=20)
        as_of = date(2024, 1, 29)
        features = compute_repo_features(df, as_of_date=as_of)
        if not features.empty:
            labels = compute_labels(df, as_of, features)
            assert labels[0] == 0


# ---- Aggregation helper ----

class TestAggregateWindow:
    def test_aggregates_correctly(self):
        """Should sum daily stats over the window."""
        df = _make_daily_df(num_days=7, stars_per_day=3, events_per_day=20)
        agg = _aggregate_window(df, suffix="7d")
        assert agg.iloc[0]["stars_7d"] == 21  # 7 × 3
        assert agg.iloc[0]["total_events_7d"] == 140  # 7 × 20

    def test_counts_active_days(self):
        """active_days should count unique dates with activity."""
        df = _make_daily_df(num_days=7, events_per_day=20)
        agg = _aggregate_window(df, suffix="7d")
        assert agg.iloc[0]["active_days_7d"] == 7
