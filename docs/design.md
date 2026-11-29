# Design Decisions

## Why GH Archive?

GH Archive records every public event on GitHub — pushes, stars, PRs, issues, forks, releases — as hourly JSON dumps. This gives us:

- **Real data at real scale**: 2-4 million events/day, not a toy dataset
- **Free and public**: no API keys, no rate limits on the archive
- **Rich event variety**: 30+ event types covering the full developer workflow
- **Historical data available**: archives go back to 2011

## Storage format: Parquet

**Considered:** CSV, JSON lines, SQLite, Parquet

| Format | Read speed | Compression | Typing | Ecosystem support |
|--------|-----------|-------------|--------|-------------------|
| CSV | Slow (full scan) | None | Weak | Universal |
| JSON | Slow | Gzip helps | None | Universal |
| SQLite | Good | None | Good | Good |
| **Parquet** | **Fast (columnar)** | **Snappy (5-10x)** | **Strong** | **Spark, DuckDB, dbt, Pandas, BigQuery** |

Parquet wins because:
- Columnar: a query on 3 of 11 columns reads only those 3
- Compression: ~25MB per hour vs ~200MB JSON
- Type safety: int64 stays int64, not "maybe a string"
- Every analytics tool reads it natively

## Partitioning: `dt=YYYY-MM-DD/hr=HH`

Hive-style partitioning so queries prune automatically:
- "Events from Jan 15" reads only `dt=2024-01-15/` (not every file)
- One hour can be rewritten without touching other hours
- DuckDB, Spark, and dbt all understand this layout natively

## Atomic writes

Every file write goes through a temp location first:
1. Write to `data/tmp/events_2024-01-15_03.parquet.tmp`
2. `rename()` to `data/parquet/dt=2024-01-15/hr=03/events.parquet`

Rename on the same filesystem is atomic. If the process dies at step 1, there's no corrupt file in the output directory. If it dies between 1 and 2, the temp file is cleaned up on next run.

## Idempotency

Running the pipeline twice for the same hour produces the same result:
- Download: skips if `.json.gz` already exists
- Parse: pure function, deterministic
- Write: atomic overwrite of the same partition

This means retries and backfills are safe by default. No deduplication logic needed.

## Flat schema

GH Archive events are deeply nested (5+ levels). We flatten to 11 columns:

```
raw JSON: {"actor": {"id": 1001, "login": "octocat", ...}, "repo": {"id": ...}, ...}
     ↓
flat:     actor_id=1001, actor_login="octocat", repo_id=..., ...
```

Why: Parquet handles flat schemas much better. Downstream SQL is `WHERE actor_login = 'x'` instead of `WHERE JSON_EXTRACT(actor, '$.login') = 'x'`.

Trade-off: We lose the full payload (commit diffs, PR bodies). The raw `.json.gz` files are kept in `data/raw/` for reprocessing if needed.

## Explicit schema

We define a PyArrow schema (`write_parquet.SCHEMA`) instead of letting PyArrow infer types from data. Without this, an hour with no PushEvents might infer `payload_size` as null-type, and later tools would see inconsistent schemas across files.

## What this design doesn't do (yet)

- **Orchestration**: No scheduler. Step 2 adds Dagster or Airflow.
- **Incremental state**: No tracking of "which hours have been ingested." Step 2 adds this.
- **Data quality**: No validation beyond JSON parsing. Step 4 adds checks.
- **Deduplication**: GH Archive guarantees one file per hour, so duplicates aren't an issue at the source level.
