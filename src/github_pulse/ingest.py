"""
Main ingestion pipeline: download → parse → write Parquet.

What this module does:
  Ties together the three steps (download, parse, write) into a single
  function you can call for one hour or a range of hours. This is the
  entry point for the CLI and for the orchestrator (Dagster/Airflow) later.

How it works:
  For each (date, hour):
    1. Download the .json.gz from GH Archive (skips if already downloaded)
    2. Parse the JSON lines into flat records
    3. Write records to partitioned Parquet (atomic, idempotent)

  Each hour is independent — if hour 3 fails, hours 0-2 are already saved
  and hour 3 can be retried without re-downloading or re-processing 0-2.

Idempotency:
  Running the same hour twice is safe:
    - download: skips if .json.gz already exists
    - parse: pure function, no side effects
    - write: overwrites the same Parquet file atomically
  This means retries and backfills just work.
"""

import logging
from datetime import date, timedelta

from github_pulse.download import download_hour
from github_pulse.parse import parse_file
from github_pulse.write_parquet import write_hour

logger = logging.getLogger(__name__)


def ingest_hour(dt: date, hour: int) -> dict:
    """
    Run the full pipeline for one hour: download → parse → Parquet.

    Args:
        dt: Date to ingest.
        hour: Hour (0-23).

    Returns:
        Dict with stats: {"date": ..., "hour": ..., "events": ..., "path": ...}
    """
    logger.info("Ingesting %s hour %d", dt, hour)

    # Step 1: Download
    gz_path = download_hour(dt, hour)

    # Step 2: Parse
    records = parse_file(gz_path)

    if not records:
        logger.warning("No events for %s hour %d — skipping write", dt, hour)
        return {"date": str(dt), "hour": hour, "events": 0, "path": None}

    # Step 3: Write Parquet
    parquet_path = write_hour(records, dt, hour)

    return {
        "date": str(dt),
        "hour": hour,
        "events": len(records),
        "path": str(parquet_path),
    }


def ingest_range(start_date: date, end_date: date,
                 hours: list[int] | None = None) -> list[dict]:
    """
    Ingest multiple hours across a date range.

    Args:
        start_date: First date (inclusive).
        end_date: Last date (inclusive).
        hours: Which hours (default: all 24). Pass [0,1,2] for just 3 hours.

    Returns:
        List of stats dicts, one per hour.
    """
    hours = hours if hours is not None else list(range(24))
    results = []
    current = start_date

    while current <= end_date:
        for h in hours:
            try:
                result = ingest_hour(current, h)
                results.append(result)
            except Exception as e:
                logger.error("Failed %s hour %d: %s", current, h, e)
                results.append({
                    "date": str(current), "hour": h,
                    "events": 0, "path": None, "error": str(e),
                })
        current += timedelta(days=1)

    total = sum(r["events"] for r in results)
    logger.info("Ingested %d events across %d hours", total, len(results))
    return results
