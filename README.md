# github-pulse

GH Archive ingestion pipeline: downloads hourly GitHub event dumps and writes them as partitioned Parquet files for downstream analytics and ML.

**Status: Step 1 (raw ingestion) — working locally.**

## What it does

[GH Archive](https://www.gharchive.org/) publishes every public GitHub event (pushes, stars, PRs, issues, forks) as hourly JSON dumps. This pipeline:

1. **Downloads** hourly `.json.gz` files from GH Archive
2. **Parses** nested JSON into a flat, consistent schema (11 columns)
3. **Writes** partitioned Parquet files (`dt=YYYY-MM-DD/hr=HH/events.parquet`)

Each step is **idempotent** — re-running the same hour is safe (skips existing downloads, overwrites Parquet atomically).

## Quickstart

```bash
# Clone and install
git clone https://github.com/ManyaEleti/github-pulse.git
cd github-pulse
pip install -e ".[dev]"

# Run tests
make test

# Ingest 3 hours of data (~5-10 min depending on internet)
make ingest-sample

# Or pick your own date/hours
python -m github_pulse.cli --date 2024-01-15 --hours 0 1 2
```

## Output

```
data/parquet/
  dt=2024-01-15/
    hr=00/events.parquet    # ~150K events, ~25MB
    hr=01/events.parquet
    hr=02/events.parquet
```

Each Parquet file has this schema:

| Column | Type | Description |
|--------|------|-------------|
| id | string | Unique event ID |
| type | string | PushEvent, WatchEvent, PullRequestEvent, etc. |
| created_at | string | ISO 8601 timestamp |
| actor_id | int64 | User who triggered the event |
| actor_login | string | GitHub username |
| repo_id | int64 | Repository ID |
| repo_name | string | e.g., "torvalds/linux" |
| org_id | int64 | Organization ID (nullable) |
| org_login | string | Organization name (nullable) |
| action | string | Sub-action: "opened", "closed", etc. (nullable) |
| payload_size | int64 | Commit count for PushEvent (nullable) |

## Project structure

```
github-pulse/
├── src/github_pulse/
│   ├── config.py          # Paths, URLs, settings
│   ├── download.py        # Stream-download from GH Archive
│   ├── parse.py           # JSON → flat records
│   ├── write_parquet.py   # Records → partitioned Parquet (atomic writes)
│   ├── ingest.py          # Orchestrates download → parse → write
│   └── cli.py             # Command-line interface
├── tests/
│   ├── test_parse.py      # 5 tests: parsing, bad JSON handling
│   ├── test_write_parquet.py  # 5 tests: partitioning, idempotency, schema
│   └── test_download.py   # 2 tests: validation, skip-existing
├── docs/
│   └── design.md          # Design decisions and trade-offs
├── .github/workflows/ci.yml  # Lint + test on push
├── pyproject.toml
├── Makefile
└── README.md
```

## Design decisions

See [docs/design.md](docs/design.md) for details. Key choices:

- **Parquet over CSV/JSON**: columnar, compressed, typed, universal tool support
- **Partition by date+hour**: enables pruning (read only the hours you need) and incremental writes
- **Atomic writes (temp → rename)**: no corrupt half-written files on crash
- **Flat schema**: deeply nested JSON flattened upfront for easy SQL/dbt queries downstream
- **Explicit PyArrow schema**: consistent types across all files, even when data varies

## What's next

- [ ] Step 2: Orchestration (Dagster or Airflow) with retries and backfill
- [ ] Step 3: DuckDB + dbt models (staging → marts)
- [ ] Step 4: Data quality checks and alerting
- [ ] Step 5: Docker, deployment, live dashboard
- [ ] Step 6: ML layer (repo breakout prediction)

## Tech stack

Python 3.10+ · PyArrow · Requests · Pytest · Ruff · GitHub Actions CI
