"""
Command-line interface for github-pulse ingestion.

Usage:
  # Ingest one hour:
  python -m github_pulse.cli --date 2024-01-15 --hours 0

  # Ingest 3 hours:
  python -m github_pulse.cli --date 2024-01-15 --hours 0 1 2

  # Ingest a full day (all 24 hours):
  python -m github_pulse.cli --date 2024-01-15

  # Ingest a date range:
  python -m github_pulse.cli --start 2024-01-15 --end 2024-01-17

Why a CLI:
  You need a way to run the pipeline from the terminal and from cron/Airflow.
  A CLI with argparse is the simplest entry point. Later, the orchestrator
  (Dagster/Airflow) will call ingest_hour() directly as a Python function,
  but the CLI remains useful for manual runs and debugging.
"""

import argparse
import logging
import sys
from datetime import datetime

from github_pulse.ingest import ingest_hour, ingest_range


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest GH Archive data into partitioned Parquet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python -m github_pulse.cli --date 2024-01-15 --hours 0 1 2
  python -m github_pulse.cli --start 2024-01-10 --end 2024-01-12
        """,
    )
    parser.add_argument("--date", type=str, help="Single date to ingest (YYYY-MM-DD)")
    parser.add_argument("--start", type=str, help="Start date for range (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date for range (YYYY-MM-DD)")
    parser.add_argument("--hours", type=int, nargs="+", default=None,
                        help="Specific hours to ingest (0-23). Default: all 24.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.date:
        dt = datetime.strptime(args.date, "%Y-%m-%d").date()
        hours = args.hours or list(range(24))
        results = []
        for h in hours:
            results.append(ingest_hour(dt, h))
    elif args.start and args.end:
        start = datetime.strptime(args.start, "%Y-%m-%d").date()
        end = datetime.strptime(args.end, "%Y-%m-%d").date()
        results = ingest_range(start, end, args.hours)
    else:
        print("Error: provide --date or --start + --end", file=sys.stderr)
        sys.exit(1)

    # Summary
    total_events = sum(r["events"] for r in results)
    errors = [r for r in results if r.get("error")]
    print(f"\nDone: {total_events:,} events across {len(results)} hours.")
    if errors:
        print(f"Errors: {len(errors)} hours failed.")
        for e in errors:
            print(f"  {e['date']} hr {e['hour']}: {e['error']}")


if __name__ == "__main__":
    main()
