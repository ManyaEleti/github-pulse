# ============================================================
# Dockerfile for GitHub Pulse data pipeline
#
# What is a Dockerfile?
#   A recipe that tells Docker how to build a container image.
#   Think of it like a script that sets up a brand new computer:
#   install Python, copy your code, install dependencies, done.
#   The result is an IMAGE — a snapshot that can run anywhere.
#
# Why Docker?
#   1. "It works on my machine" → it works everywhere
#   2. Same environment in dev, CI, and production
#   3. Easy to deploy to AWS ECS, Google Cloud Run, etc.
#   4. Interviewers EXPECT to see a Dockerfile in data projects
#
# What is a multi-stage build?
#   We use two stages:
#   Stage 1 (builder): installs everything, runs tests
#   Stage 2 (runtime): copies only what's needed to run
#   This makes the final image smaller (no test code, no build tools)
#
# How to use:
#   docker build -t github-pulse .
#   docker run github-pulse python -m github_pulse.cli --date 2024-01-15 --hours 0
# ============================================================

# ------ Stage 1: Builder (install + test) ------
FROM python:3.11-slim AS builder

# Why slim? It's 150MB instead of 900MB. We add only what we need.
WORKDIR /app

# Copy dependency files first (Docker caches this layer)
# If pyproject.toml hasn't changed, Docker reuses the cached layer
# and skips the slow pip install step. This is called LAYER CACHING.
COPY pyproject.toml .
COPY src/ src/

# Install the package and dev dependencies
RUN pip install --no-cache-dir -e ".[dev]"

# Copy everything else (tests, transform, etc.)
COPY . .

# Run tests during build — if tests fail, the image doesn't get built.
# This is a safety net: you can't deploy broken code.
RUN python -m pytest --tb=short

# Run linter during build — catches style issues early
RUN ruff check src/ tests/


# ------ Stage 2: Runtime (lean image for production) ------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install only production dependencies (no dev/test tools)
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

# Copy transform directory (dbt models) for warehouse builds
COPY transform/ transform/

# Copy Makefile for convenience commands
COPY Makefile .

# Create data and model directories
RUN mkdir -p data/raw data/parquet data/tmp models mlruns

# Default command: show help
CMD ["python", "-m", "github_pulse.cli", "--help"]
