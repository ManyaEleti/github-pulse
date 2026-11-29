"""
Configuration for the github-pulse ingestion pipeline.

Why this file exists:
  Every pipeline needs a single place where paths, URLs, and settings live.
  Hardcoding them inside functions makes the code fragile — one path change
  means editing five files. This module defines them once so the rest of the
  code just imports what it needs.

What each setting does:
  GH_ARCHIVE_URL_TEMPLATE: The URL pattern for GH Archive hourly dumps.
      GH Archive publishes one gzipped JSON file per hour of GitHub activity.
      We fill in {date} and {hour} to download a specific hour.
  RAW_DATA_DIR: Where downloaded raw .json.gz files land before processing.
  PARQUET_DATA_DIR: Where the final Parquet files are written, partitioned
      by date and hour (e.g., data/parquet/dt=2024-01-15/hr=03/events.parquet).
  TEMP_DIR: Scratch space for in-progress writes. We write here first, then
      atomically move to the final location — this prevents half-written files
      from appearing in the output if the process crashes mid-write.
"""

from pathlib import Path

# Base directories — all relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PARQUET_DATA_DIR = PROJECT_ROOT / "data" / "parquet"
TEMP_DIR = PROJECT_ROOT / "data" / "tmp"

# GH Archive serves hourly dumps at this URL pattern
# Example: https://data.gharchive.org/2024-01-15-3.json.gz
GH_ARCHIVE_URL_TEMPLATE = "https://data.gharchive.org/{date}-{hour}.json.gz"

# Parquet settings
PARQUET_ROW_GROUP_SIZE = 100_000  # rows per row group — balances read speed vs memory

# Event types we care about (the most useful ones for analysis)
# GH Archive has ~30+ event types; we keep all by default but this list
# is useful for filtering in later pipeline stages
CORE_EVENT_TYPES = [
    "PushEvent",
    "PullRequestEvent",
    "IssuesEvent",
    "WatchEvent",          # stars
    "ForkEvent",
    "CreateEvent",
    "DeleteEvent",
    "IssueCommentEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "ReleaseEvent",
    "CommitCommentEvent",
]
