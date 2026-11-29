.PHONY: install test lint clean ingest-sample dagster-dev dbt-build dbt-test

## Install the package and dev dependencies
install:
	pip install -e ".[dev]"

## Run all tests
test:
	python -m pytest

## Run linter
lint:
	ruff check src/ tests/

## Ingest a small sample (3 hours from Jan 15, 2024)
ingest-sample:
	python -m github_pulse.cli --date 2024-01-15 --hours 0 1 2

## Start Dagster dev server (web UI at http://localhost:3000)
dagster-dev:
	dagster dev -m github_pulse.dagster.definitions

## Run dbt models (build warehouse tables)
dbt-build:
	cd transform && dbt run --profiles-dir .

## Run dbt tests (check data quality)
dbt-test:
	cd transform && dbt test --profiles-dir .

## Remove generated data (keeps raw downloads)
clean:
	rm -rf data/parquet data/tmp data/github_pulse.duckdb
