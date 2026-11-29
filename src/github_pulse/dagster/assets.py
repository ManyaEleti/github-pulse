"""
Dagster assets for the GitHub Pulse ingestion pipeline.

What is a Dagster asset?
  An asset is a piece of data that your pipeline produces. Think of it
  like a product on an assembly line — raw materials go in, finished
  product comes out. Dagster tracks each asset: when it was last built,
  whether it succeeded, and how long it took.

  In our case, we have 3 assets in a chain:
    raw_gh_archive_hour  →  parsed_events  →  parquet_hour
    (download .json.gz)     (parse to dicts)   (write Parquet)

Why assets instead of ops?
  Dagster has two styles: "ops" (old) and "assets" (new, recommended).
  Assets are better because:
    1. They're named after the DATA they produce, not the CODE that runs
    2. Dagster automatically tracks lineage (which asset feeds which)
    3. You can materialize (build) any asset independently
    4. The Dagster UI shows a graph of your data, not just your code

How this connects to our existing code:
  Each asset calls the functions we already wrote in Step 1:
    - raw_gh_archive_hour  → calls download.download_hour()
    - parsed_events        → calls parse.parse_file()
    - parquet_hour         → calls write_parquet.write_hour()

  We didn't rewrite any logic — we just wrapped it in Dagster's asset
  decorator so Dagster knows about it and can orchestrate it.

What is RetryPolicy?
  If a download fails (network timeout, server error), we don't want
  the whole pipeline to crash. RetryPolicy tells Dagster: "Try again
  up to 3 times, waiting 30 seconds between attempts." This is how
  production pipelines handle flaky networks.

What is MetadataValue?
  After each asset runs, we attach metadata (like "downloaded 2.3 MB"
  or "parsed 45,000 events"). This shows up in the Dagster UI so you
  can quickly see what happened without reading logs.
"""

import logging
from datetime import date, datetime, timezone
from pathlib import Path

import dagster as dg

from github_pulse.download import download_hour
from github_pulse.parse import parse_file
from github_pulse.quality import run_quality_checks
from github_pulse.write_parquet import write_hour

logger = logging.getLogger(__name__)

# --- Retry policy: retry up to 3 times with 30s delay ---
# Why: network calls fail sometimes (timeout, rate limit, server error).
# Without retries, one hiccup at 3 AM kills your whole pipeline.
DOWNLOAD_RETRY = dg.RetryPolicy(
    max_retries=3,
    delay=30,  # seconds between retries
    backoff=dg.Backoff.EXPONENTIAL,  # 30s, 60s, 120s — backs off so we don't hammer the server
)


def _get_target_hour() -> tuple[date, int]:
    """
    Determine which hour to ingest.

    Why this logic:
      GH Archive publishes data ~1 hour after the hour ends. So at
      2024-01-15 14:30 UTC, the latest available file is hour 13
      (13:00-13:59). We subtract 2 hours from "now" to be safe — this
      gives GH Archive time to publish and avoids hitting a file that
      doesn't exist yet.

    Returns:
      (date, hour) tuple for the hour we should ingest.
    """
    now = datetime.now(timezone.utc)
    # Subtract 2 hours for safety margin (GH Archive has ~1hr delay)
    target = now.replace(minute=0, second=0, microsecond=0)
    target_hour = target.hour - 2
    target_date = target.date()

    if target_hour < 0:
        # Wrapped to previous day (e.g., 1 AM UTC - 2 = hour 23 yesterday)
        from datetime import timedelta
        target_date = target_date - timedelta(days=1)
        target_hour = 24 + target_hour

    return target_date, target_hour


@dg.asset(
    description="Raw GH Archive .json.gz file for one hour",
    retry_policy=DOWNLOAD_RETRY,
    metadata={"layer": "raw", "format": "json.gz"},
    kinds={"python", "gharchive"},
)
def raw_gh_archive_hour(context: dg.AssetExecutionContext) -> dg.Output:
    """
    Download one hour of GitHub events from GH Archive.

    What happens:
      1. Figures out which hour to download (current hour minus 2)
      2. Downloads the .json.gz file (skips if already downloaded)
      3. Returns the file path so the next asset can find it

    The retry_policy above means: if the download fails (network issue,
    server error), Dagster will retry up to 3 times with exponential
    backoff (30s, 60s, 120s).
    """
    target_date, target_hour = _get_target_hour()
    context.log.info(f"Downloading GH Archive: {target_date} hour {target_hour}")

    gz_path = download_hour(target_date, target_hour)

    file_size_mb = gz_path.stat().st_size / (1024 * 1024)
    context.log.info(f"Downloaded {file_size_mb:.1f} MB to {gz_path}")

    return dg.Output(
        value={"path": str(gz_path), "date": str(target_date), "hour": target_hour},
        metadata={
            "file_path": dg.MetadataValue.path(str(gz_path)),
            "file_size_mb": dg.MetadataValue.float(round(file_size_mb, 2)),
            "date": dg.MetadataValue.text(str(target_date)),
            "hour": dg.MetadataValue.int(target_hour),
        },
    )


@dg.asset(
    description="Parsed GitHub events as flat Python dicts",
    metadata={"layer": "staging"},
    kinds={"python"},
)
def parsed_events(
    context: dg.AssetExecutionContext,
    raw_gh_archive_hour: dict,
) -> dg.Output:
    """
    Parse the downloaded .json.gz into flat event records.

    What happens:
      1. Receives the file path from raw_gh_archive_hour
      2. Reads each JSON line, extracts the 11 fields we care about
      3. Skips any malformed lines (logs a warning, doesn't crash)
      4. Returns the list of parsed records

    Why is this a separate asset?
      If parsing fails, Dagster doesn't re-download the file — it
      retries just the parsing step. Each asset is independently
      retriable. This saves time and bandwidth.
    """
    from pathlib import Path
    gz_path = Path(raw_gh_archive_hour["path"])
    context.log.info(f"Parsing {gz_path}")

    records = parse_file(gz_path)

    context.log.info(f"Parsed {len(records)} events")

    # Quick stats for the UI
    event_types = {}
    for r in records:
        t = r.get("type", "unknown")
        event_types[t] = event_types.get(t, 0) + 1

    return dg.Output(
        value={
            "records": records,
            "date": raw_gh_archive_hour["date"],
            "hour": raw_gh_archive_hour["hour"],
        },
        metadata={
            "event_count": dg.MetadataValue.int(len(records)),
            "event_types": dg.MetadataValue.json(event_types),
            "date": dg.MetadataValue.text(raw_gh_archive_hour["date"]),
            "hour": dg.MetadataValue.int(raw_gh_archive_hour["hour"]),
        },
    )


@dg.asset(
    description="Partitioned Parquet file: data/parquet/dt=YYYY-MM-DD/hr=HH/events.parquet",
    metadata={"layer": "curated", "format": "parquet"},
    kinds={"python", "parquet"},
)
def parquet_hour(
    context: dg.AssetExecutionContext,
    parsed_events: dict,
) -> dg.Output:
    """
    Write parsed events to partitioned Parquet.

    What happens:
      1. Receives the parsed records from parsed_events
      2. Writes them to data/parquet/dt=2024-01-15/hr=03/events.parquet
      3. Uses atomic writes (temp file → rename) so a crash can't
         leave a half-written file
      4. Idempotent — running the same hour twice overwrites cleanly

    After this asset completes, the data is ready for querying with
    DuckDB, Spark, or any tool that reads Parquet.
    """
    records = parsed_events["records"]
    dt = date.fromisoformat(parsed_events["date"])
    hour = parsed_events["hour"]

    if not records:
        context.log.warning(f"No events for {dt} hour {hour} — skipping write")
        return dg.Output(
            value={"path": None, "events": 0},
            metadata={
                "event_count": dg.MetadataValue.int(0),
                "status": dg.MetadataValue.text("skipped — no events"),
            },
        )

    context.log.info(f"Writing {len(records)} events to Parquet: {dt} hour {hour}")
    parquet_path = write_hour(records, dt, hour)

    file_size_mb = parquet_path.stat().st_size / (1024 * 1024)

    return dg.Output(
        value={"path": str(parquet_path), "events": len(records)},
        metadata={
            "parquet_path": dg.MetadataValue.path(str(parquet_path)),
            "event_count": dg.MetadataValue.int(len(records)),
            "file_size_mb": dg.MetadataValue.float(round(file_size_mb, 2)),
            "compression": dg.MetadataValue.text("snappy"),
        },
    )


@dg.asset(
    description="Data quality report for the ingested hour",
    metadata={"layer": "quality"},
    kinds={"python"},
)
def quality_report(
    context: dg.AssetExecutionContext,
    parsed_events: dict,
) -> dg.Output:
    """
    Run data quality checks on parsed events and produce a report.

    What happens:
      1. Receives parsed records from parsed_events
      2. Runs all quality checks (nulls, types, volume, timestamps, etc.)
      3. Logs warnings for any WARN or FAIL checks
      4. Returns the quality report as metadata in Dagster UI

    Why is this a separate asset?
      Quality checks run AFTER parsing but independently of Parquet writing.
      This means:
      - Quality issues don't block data writing (data still lands)
      - You can see quality trends in the Dagster UI over time
      - Failed quality checks can trigger alerts without stopping the pipeline

    In production, a FAIL here would trigger a PagerDuty/Slack alert.
    """
    records = parsed_events["records"]
    dt = date.fromisoformat(parsed_events["date"])
    hour = parsed_events["hour"]

    report = run_quality_checks(records, dt, hour)

    context.log.info(report.summary())
    for check in report.checks:
        if check.status.value == "FAIL":
            context.log.error(f"FAIL: {check.name} — {check.message}")
        elif check.status.value == "WARN":
            context.log.warning(f"WARN: {check.name} — {check.message}")

    return dg.Output(
        value=report.to_dict(),
        metadata={
            "overall_status": dg.MetadataValue.text(report.overall_status.value),
            "passed": dg.MetadataValue.int(report.passed),
            "warned": dg.MetadataValue.int(report.warned),
            "failed": dg.MetadataValue.int(report.failed),
            "summary": dg.MetadataValue.text(report.summary()),
            "checks": dg.MetadataValue.json(report.to_dict()["checks"]),
        },
    )


# ---------------------------------------------------------------------------
# ML assets
# ---------------------------------------------------------------------------

@dg.asset(
    description="Trained XGBoost breakout prediction model with evaluation metrics",
    metadata={"layer": "ml", "format": "xgboost_json"},
    kinds={"python", "ml"},
)
def trained_breakout_model(
    context: dg.AssetExecutionContext,
) -> dg.Output:
    """
    Train the breakout prediction model on the latest data.

    What happens:
      1. Loads daily_repo_activity from DuckDB (built by dbt in Step 3)
      2. Builds features: 22 columns describing each repo's recent activity
      3. Splits data by TIME (not random — prevents data leakage)
      4. Trains XGBoost with class imbalance handling
      5. Evaluates on the held-out test set
      6. Logs everything to MLflow for experiment tracking
      7. Saves the model to disk for the prediction API

    Why is this a Dagster asset?
      - Dagster tracks WHEN the model was last trained
      - You can retrain on demand by clicking "Materialize" in the UI
      - Training history shows up in the Dagster timeline
      - In production, you'd schedule this weekly or on new data arrival

    What is MLflow?
      A tool that records every training run: parameters, metrics, and
      the model itself. So when someone asks "which model version is in
      production?", you have a clear answer.
    """
    from github_pulse.config import PROJECT_ROOT
    from github_pulse.train import run_training_pipeline

    db_path = PROJECT_ROOT / "data" / "github_pulse.duckdb"

    if not Path(db_path).exists():
        context.log.warning("DuckDB not found at %s — run dbt first", db_path)
        return dg.Output(
            value={"error": "No database — run dbt to build mart tables first"},
            metadata={"status": dg.MetadataValue.text("skipped — no database")},
        )

    context.log.info("Starting model training pipeline...")
    result = run_training_pipeline(db_path=db_path, use_mlflow=True)

    if "error" in result:
        context.log.warning("Training failed: %s", result["error"])
        return dg.Output(
            value=result,
            metadata={"status": dg.MetadataValue.text(result["error"])},
        )

    metrics = result["metrics"]
    context.log.info(
        "Model trained — F1: %.3f, AUC: %.3f, Precision: %.3f, Recall: %.3f",
        metrics["f1"], metrics["auc"], metrics["precision"], metrics["recall"],
    )

    return dg.Output(
        value=result,
        metadata={
            "model_path": dg.MetadataValue.path(result["model_path"]),
            "train_size": dg.MetadataValue.int(result["train_size"]),
            "test_size": dg.MetadataValue.int(result["test_size"]),
            "precision": dg.MetadataValue.float(round(metrics["precision"], 4)),
            "recall": dg.MetadataValue.float(round(metrics["recall"], 4)),
            "f1": dg.MetadataValue.float(round(metrics["f1"], 4)),
            "auc": dg.MetadataValue.float(round(metrics["auc"], 4)),
        },
    )
