# GitHub Pulse

A production-style data + ML platform that ingests GitHub's public event stream, transforms it through a warehouse, validates data quality, trains a breakout prediction model, and serves predictions via a REST API — built to demonstrate real-world data and ML engineering patterns.

**Status: Steps 1–6 complete (ingestion → orchestration → warehouse → quality → Docker/CI → ML).**

## What it does

[GH Archive](https://www.gharchive.org/) publishes every public GitHub event (pushes, stars, PRs, issues, forks) as hourly JSON dumps. This pipeline:

1. **Downloads** hourly `.json.gz` files from GH Archive
2. **Parses** nested JSON into a flat, consistent schema (11 columns)
3. **Writes** partitioned Parquet files (`dt=YYYY-MM-DD/hr=HH/events.parquet`)
4. **Orchestrates** the pipeline with Dagster (scheduling, retries, backfill)
5. **Transforms** data in DuckDB via dbt (staging → mart models)
6. **Validates** data quality with automated checks (volume, schema, freshness)
7. **Containerizes** everything with Docker for reproducible deployment
8. **Engineers features** (22 columns: rolling windows, acceleration ratios)
9. **Trains** XGBoost breakout prediction model with MLflow experiment tracking
10. **Serves** predictions via FastAPI REST API (`POST /predict`)

Each step is **idempotent** — re-running the same hour is safe.

## Quickstart

```bash
# Clone and install
git clone https://github.com/ManyaEleti/github-pulse.git
cd github-pulse
pip install -e ".[dev]"

# Run all tests (78 Python + 18 dbt tests)
make test

# Ingest 3 hours of data (~5-10 min)
make ingest-sample

# Or use Docker (no local Python needed)
docker compose run pipeline python -m github_pulse.cli --date 2024-01-15 --hours 0
```

## Architecture

```
GH Archive (hourly JSON dumps)
    │
    ▼
[Download] → raw .json.gz files
    │
    ▼
[Parse] → flat records (11 columns)
    │
    ▼
[Write Parquet] → partitioned files (dt=YYYY-MM-DD/hr=HH/)
    │
    ▼
[Quality Checks] → volume, nulls, types, freshness, parse errors
    │
    ▼
[DuckDB + dbt] → staging views → mart tables
    │                              ├── daily_repo_activity
    │                              └── top_repos_weekly
    ▼
[Dagster] → orchestration, scheduling, monitoring
    │
    ▼
[Feature Engineering] → 22 ML features (rolling windows, acceleration)
    │
    ▼
[XGBoost Training] → breakout prediction model (MLflow tracked)
    │
    ▼
[FastAPI] → POST /predict → breakout probability
```

## Data quality

The quality module runs 10 automated checks on every batch:

| Check | What it catches |
|-------|----------------|
| Row count | Download failures, partial data, duplicates |
| Null fields | Missing IDs, timestamps, usernames |
| Event types | Schema changes in GH Archive |
| Timestamp range | Wrong date/hour, timezone issues |
| Parse errors | JSON format changes, corruption |
| Positive IDs | Parse bugs producing invalid IDs |

Each check returns PASS, WARN, or FAIL with configurable thresholds.

## Project structure

```
github-pulse/
├── src/github_pulse/
│   ├── config.py              # Paths, URLs, settings
│   ├── download.py            # Stream-download from GH Archive
│   ├── parse.py               # JSON → flat records
│   ├── write_parquet.py       # Records → partitioned Parquet
│   ├── ingest.py              # Orchestrates download → parse → write
│   ├── quality.py             # Data quality checks (6 checks, 3 severity levels)
│   ├── features.py            # ML feature engineering (22 features, rolling windows)
│   ├── train.py               # XGBoost training pipeline with MLflow tracking
│   ├── api.py                 # FastAPI prediction API (3 endpoints)
│   ├── cli.py                 # Command-line interface
│   └── dagster/
│       ├── assets.py          # 5 Dagster assets (raw → parsed → parquet + quality + ML)
│       ├── schedules.py       # Hourly ingestion schedule
│       └── definitions.py     # Dagster definitions entry point
├── transform/
│   ├── dbt_project.yml        # dbt configuration
│   ├── profiles.yml           # DuckDB connection profile
│   └── models/
│       ├── staging/
│       │   ├── sources.yml    # Parquet source definitions
│       │   ├── stg_events.sql # Staging view (type casting, cleanup)
│       │   └── stg_events.yml # Column tests
│       └── marts/
│           ├── daily_repo_activity.sql  # Daily aggregations per repo
│           ├── top_repos_weekly.sql     # Weekly rankings
│           └── marts.yml                # Mart tests
├── tests/
│   ├── test_parse.py              # 5 tests
│   ├── test_write_parquet.py      # 5 tests
│   ├── test_download.py           # 2 tests
│   ├── test_quality.py            # 23 tests
│   ├── test_dagster_assets.py     # 7 tests
│   ├── test_features.py           # 12 tests
│   ├── test_train.py              # 12 tests
│   └── test_api.py                # 12 tests
├── Dockerfile                 # Multi-stage build (builder + runtime)
├── docker-compose.yml         # One-command local run
├── .dockerignore              # Keep image small
├── .github/workflows/ci.yml  # Lint + test + Docker build
├── pyproject.toml
├── Makefile
└── README.md
```

## Design decisions

See [docs/design.md](docs/design.md) for details. Key choices:

- **Parquet over CSV/JSON**: columnar, compressed, typed, universal tool support
- **Partition by date+hour**: enables pruning and incremental writes
- **Atomic writes (temp → rename)**: no corrupt files on crash
- **Flat schema**: nested JSON flattened upfront for SQL/dbt queries
- **DuckDB**: in-process analytical database, reads Parquet directly
- **dbt layers**: raw → staging (type casting) → marts (business logic)
- **Quality-as-code**: checks run programmatically, not ad-hoc queries
- **Multi-stage Docker**: tests run in builder, runtime image stays lean

## What's next

- [x] Step 1: Raw ingestion pipeline
- [x] Step 2: Dagster orchestration
- [x] Step 3: DuckDB + dbt warehouse
- [x] Step 4: Data quality checks
- [x] Step 5: Docker + CI/CD
- [x] Step 6: ML layer (feature engineering → XGBoost → FastAPI → Dagster integration)

## Tech stack

Python 3.10+ · PyArrow · DuckDB · dbt · Dagster · XGBoost · MLflow · FastAPI · scikit-learn · Docker · Pytest · Ruff · GitHub Actions
