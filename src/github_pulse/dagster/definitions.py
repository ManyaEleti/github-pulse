"""
Dagster Definitions — the entry point that ties everything together.

What is this file?
  This is the "main" file for Dagster. When you run `dagster dev`,
  Dagster looks for a Definitions object to know what assets, schedules,
  and resources your project has. Think of it as the table of contents
  for your entire pipeline.

Why is it called "definitions"?
  Dagster's convention — the Definitions object "defines" your entire
  data platform in one place. This makes it easy to see at a glance
  what your pipeline does:
    - Which assets exist (what data is produced)
    - What schedules exist (when things run)
    - What resources are available (databases, APIs, etc.)

How to run:
  Development:
    dagster dev -m github_pulse.dagster.definitions

  This starts the Dagster web UI (Dagit) at http://localhost:3000
  where you can:
    1. See your asset graph (visual diagram of the pipeline)
    2. Manually trigger a run (click "Materialize all")
    3. See run history, logs, and metadata
    4. Monitor the hourly schedule
"""

import dagster as dg

from github_pulse.dagster.assets import (
    parquet_hour,
    parsed_events,
    quality_report,
    raw_gh_archive_hour,
    trained_breakout_model,
)
from github_pulse.dagster.schedules import hourly_ingestion_schedule

defs = dg.Definitions(
    assets=[
        raw_gh_archive_hour,
        parsed_events,
        parquet_hour,
        quality_report,
        trained_breakout_model,
    ],
    schedules=[hourly_ingestion_schedule],
)
