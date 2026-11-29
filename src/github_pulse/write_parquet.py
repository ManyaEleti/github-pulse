"""
Write parsed events to partitioned Parquet files.

What this module does:
  Takes the flat event records from parse.py and writes them as Parquet
  files, partitioned by date and hour:

    data/parquet/
      dt=2024-01-15/
        hr=00/events.parquet
        hr=01/events.parquet
        ...
      dt=2024-01-16/
        hr=00/events.parquet

Why Parquet (not CSV, not JSON):
  - Columnar format: queries that touch 3 columns out of 11 only read
    those 3. CSV reads every column every time.
  - Compressed: ~5-10x smaller than JSON. A 200MB .json.gz hour becomes
    ~30MB Parquet.
  - Typed: columns have real types (int64, string, timestamp), not
    "everything is a string" like CSV.
  - Ecosystem: every data tool (Spark, DuckDB, Pandas, dbt, BigQuery)
    reads Parquet natively.

Why partition by date and hour:
  - Pruning: "give me all events from Jan 15" reads only the dt=2024-01-15
    folder. Without partitions, it scans every file.
  - Incremental: re-running one hour overwrites only that hour's file.
    Nothing else is touched.

Why atomic writes (write to temp, then rename):
  Same reason as in download.py. If the process crashes while writing
  Parquet, we don't want a corrupt file in the output directory. Write
  to data/tmp/ first, then rename into the partition folder. The file
  either fully exists or doesn't.

Idempotency:
  Running the same hour twice produces the exact same output. The second
  run overwrites the first (atomic rename handles this). This means you
  can safely retry or backfill without worrying about duplicates.
"""

import logging
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from github_pulse.config import PARQUET_DATA_DIR, PARQUET_ROW_GROUP_SIZE, TEMP_DIR

logger = logging.getLogger(__name__)

# Schema: explicitly typed so Parquet files are consistent across runs.
# Without this, PyArrow infers types from data, and an hour with no
# PushEvents might infer payload_size as null-type instead of int64.
SCHEMA = pa.schema([
    ("id", pa.string()),
    ("type", pa.string()),
    ("created_at", pa.string()),       # ISO 8601; cast to timestamp in dbt
    ("actor_id", pa.int64()),
    ("actor_login", pa.string()),
    ("repo_id", pa.int64()),
    ("repo_name", pa.string()),
    ("org_id", pa.int64()),
    ("org_login", pa.string()),
    ("action", pa.string()),
    ("payload_size", pa.int64()),
])


def write_hour(records: list[dict], dt: date, hour: int,
               output_dir: Path | None = None) -> Path:
    """
    Write parsed events for one hour to a partitioned Parquet file.

    The output path is: <output_dir>/dt=YYYY-MM-DD/hr=HH/events.parquet

    Args:
        records: List of flat event dicts from parse.parse_event().
        dt: The date this data belongs to.
        hour: The hour (0-23).
        output_dir: Base directory for Parquet output. Defaults to config.

    Returns:
        Path to the written Parquet file.

    Raises:
        ValueError: If records is empty (don't write empty files).
    """
    if not records:
        raise ValueError(f"No records to write for {dt} hour {hour}")

    output_dir = output_dir or PARQUET_DATA_DIR
    date_str = dt.strftime("%Y-%m-%d")

    # Partition path: dt=2024-01-15/hr=03/events.parquet
    partition_dir = output_dir / f"dt={date_str}" / f"hr={hour:02d}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    final_path = partition_dir / "events.parquet"

    # Build Arrow table with explicit schema
    table = pa.table(
        {field.name: [r.get(field.name) for r in records] for field in SCHEMA},
        schema=SCHEMA,
    )

    # Atomic write: temp file → rename
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = TEMP_DIR / f"events_{date_str}_{hour:02d}.parquet.tmp"

    try:
        pq.write_table(
            table,
            temp_path,
            row_group_size=PARQUET_ROW_GROUP_SIZE,
            compression="snappy",
        )
        # Atomic rename (same filesystem, so this is instant)
        temp_path.rename(final_path)

        logger.info(
            "Wrote %d events to %s (%.1f MB)",
            len(records), final_path,
            final_path.stat().st_size / 1_048_576,
        )
        return final_path

    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
