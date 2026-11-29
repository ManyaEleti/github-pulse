"""
Dagster orchestration layer for GitHub Pulse.

What is this package?
  This is the "brain" of the pipeline — it tells Dagster what to run,
  when to run it, and what to do if something fails. Instead of you
  typing commands manually, Dagster handles everything automatically.

Why a separate package?
  We keep orchestration separate from business logic (download, parse,
  write_parquet). This means:
    1. The core pipeline works without Dagster (you can still use the CLI)
    2. You could swap Dagster for Airflow later without rewriting the pipeline
    3. Tests for business logic stay simple — no Dagster dependency needed
"""
