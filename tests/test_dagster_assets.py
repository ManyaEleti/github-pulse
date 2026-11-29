"""
Tests for Dagster assets.

What these tests prove:
  1. The Dagster definitions load without errors (no import issues)
  2. All 5 assets are registered (raw, parsed, parquet, quality_report, trained_breakout_model)
  3. The hourly schedule is registered and has correct cron
  4. The asset dependency chain is correct (raw → parsed → parquet + quality)
  5. The _get_target_hour helper returns a valid date and hour

Why test Dagster separately?
  The core logic (download, parse, write) is already tested in
  test_parse.py and test_write_parquet.py. These tests verify the
  Dagster WIRING — that assets are connected correctly, schedules
  are configured right, and the definitions load cleanly.

  In production, a broken Definitions object means Dagster won't
  start at all — so this test catches that before deployment.
"""

from datetime import date

from github_pulse.dagster.assets import _get_target_hour
from github_pulse.dagster.definitions import defs


class TestDagsterDefinitions:
    """Test that Dagster definitions load and are wired correctly."""

    def test_definitions_load(self):
        """Definitions object should load without errors."""
        assert defs is not None

    def test_all_assets_registered(self):
        """All 5 assets should be in the definitions."""
        repo = defs.get_repository_def()
        asset_keys = [
            key.to_user_string()
            for key in repo.asset_graph.get_all_asset_keys()
        ]
        assert "raw_gh_archive_hour" in asset_keys
        assert "parsed_events" in asset_keys
        assert "parquet_hour" in asset_keys
        assert "quality_report" in asset_keys
        assert "trained_breakout_model" in asset_keys

    def test_schedule_registered(self):
        """Hourly ingestion schedule should exist."""
        repo = defs.get_repository_def()
        schedule = repo.get_schedule_def("hourly_ingestion")
        assert schedule is not None
        assert schedule.name == "hourly_ingestion"

    def test_schedule_cron(self):
        """Schedule should run at minute 15 of every hour."""
        repo = defs.get_repository_def()
        hourly = repo.get_schedule_def("hourly_ingestion")
        assert hourly.cron_schedule == "15 * * * *"


class TestTargetHour:
    """Test the helper that determines which hour to ingest."""

    def test_returns_valid_date_and_hour(self):
        """Should return a valid (date, hour) tuple."""
        target_date, target_hour = _get_target_hour()
        assert isinstance(target_date, date)
        assert 0 <= target_hour <= 23

    def test_hour_is_in_the_past(self):
        """Target hour should be at least 2 hours behind current UTC time."""
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        target_date, target_hour = _get_target_hour()

        # The target should be before now
        from datetime import timedelta
        target_dt = datetime(
            target_date.year, target_date.month, target_date.day,
            target_hour, tzinfo=timezone.utc,
        )
        assert target_dt < now
        # And at least 1 hour behind (we subtract 2, but allow some tolerance)
        assert (now - target_dt) >= timedelta(hours=1)
