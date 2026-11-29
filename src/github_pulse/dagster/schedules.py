"""
Dagster schedules for GitHub Pulse.

What is a schedule?
  A schedule tells Dagster: "Run this pipeline automatically at a
  specific time." Just like a cron job, but with a web UI to monitor
  it, automatic retries, and built-in logging.

  Our schedule: run the full ingestion pipeline every hour.

Why hourly?
  GH Archive publishes one file per hour. We want our data warehouse
  to stay fresh — at most 2 hours behind real-time. This is called
  "near-real-time" ingestion, which is what most companies use for
  analytics pipelines. (True real-time uses Kafka, which is project D2.)

What is a cron string?
  "0 * * * *" means "at minute 0 of every hour."
  It's a 5-field format: minute hour day-of-month month day-of-week
  Examples:
    "0 * * * *"    = every hour at :00
    "*/15 * * * *" = every 15 minutes
    "0 9 * * 1-5"  = weekdays at 9 AM

What is AssetSelection?
  It tells the schedule which assets to build. We use
  AssetSelection.all() to build the full chain:
    raw_gh_archive_hour → parsed_events → parquet_hour
  Dagster figures out the correct order automatically from the
  dependency graph (because parsed_events depends on raw_gh_archive_hour,
  etc.).

What is DefaultScheduleStatus.RUNNING?
  When you deploy Dagster, the schedule starts in RUNNING state
  automatically — you don't have to manually click "start" in the UI.
  For development, you can still pause it from the Dagster UI.
"""

import dagster as dg

hourly_ingestion_schedule = dg.ScheduleDefinition(
    name="hourly_ingestion",
    # Run at minute 15 past every hour — gives GH Archive time to publish
    cron_schedule="15 * * * *",
    target=dg.AssetSelection.all(),
    default_status=dg.DefaultScheduleStatus.RUNNING,
    description=(
        "Ingest one hour of GH Archive data every hour. "
        "Runs at :15 past the hour to allow GH Archive publication delay."
    ),
)
