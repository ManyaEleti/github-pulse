"""
Data quality checks for the GitHub Pulse pipeline.

What this module does:
  Validates data at every stage of the pipeline — after ingestion, after
  parsing, and after warehouse loading. Think of it as "unit tests for data."
  Each check returns a result: PASS, WARN, or FAIL.

Why data quality matters:
  In production, bad data is SILENT. A null actor_login doesn't crash your
  pipeline — it just makes your ML model think nobody contributed to a repo.
  Quality checks catch these problems BEFORE they reach analytics or ML.

  In interviews, this is a differentiator. Most portfolio projects just move
  data. This one validates it, tracks error rates, and raises alerts — just
  like a production pipeline at Uber, Netflix, or Airbnb would.

How it works:
  1. Each check is a function that takes data and returns a CheckResult
  2. run_quality_checks() runs all checks on a batch of records
  3. QualityReport summarizes results with pass/warn/fail counts
  4. The Dagster asset (Step 2) calls this after each ingestion hour

What we check:
  - Schema: required columns are present and non-null
  - Values: event types are from the known set, IDs are positive
  - Volume: row count is within expected range for 1 hour of GH Archive
  - Freshness: timestamps are recent (not stale data from wrong date)
  - Parse quality: bad-line rate is below threshold
"""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from github_pulse.config import CORE_EVENT_TYPES

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class CheckStatus(Enum):
    """Result of a single quality check."""
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class CheckResult:
    """
    One quality check result.

    Attributes:
        name: Short name like "null_event_id" or "volume_check"
        status: PASS, WARN, or FAIL
        message: Human-readable description of what happened
        metric: Optional numeric value (e.g., null count, row count)
    """
    name: str
    status: CheckStatus
    message: str
    metric: float | None = None


@dataclass
class QualityReport:
    """
    Summary of all quality checks for one batch of data.

    What gets recorded:
      - Which date/hour was checked
      - Every individual check result
      - Overall pass/warn/fail counts
      - Timestamp of when the check ran
    """
    target_date: str
    target_hour: int
    checks: list[CheckResult] = field(default_factory=list)
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == CheckStatus.PASS)

    @property
    def warned(self) -> int:
        return sum(1 for c in self.checks if c.status == CheckStatus.WARN)

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if c.status == CheckStatus.FAIL)

    @property
    def overall_status(self) -> CheckStatus:
        """Worst status across all checks."""
        if self.failed > 0:
            return CheckStatus.FAIL
        if self.warned > 0:
            return CheckStatus.WARN
        return CheckStatus.PASS

    def summary(self) -> str:
        """One-line summary for logs and alerts."""
        return (
            f"Quality {self.overall_status.value} for {self.target_date} "
            f"hour {self.target_hour:02d}: "
            f"{self.passed} passed, {self.warned} warned, {self.failed} failed"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for JSON storage."""
        return {
            "target_date": self.target_date,
            "target_hour": self.target_hour,
            "checked_at": self.checked_at,
            "overall_status": self.overall_status.value,
            "passed": self.passed,
            "warned": self.warned,
            "failed": self.failed,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status.value,
                    "message": c.message,
                    "metric": c.metric,
                }
                for c in self.checks
            ],
        }


# ---------------------------------------------------------------------------
# Individual quality checks
# ---------------------------------------------------------------------------

# Thresholds — tune these based on observed data patterns
MIN_ROWS_PER_HOUR = 50_000       # GH Archive typically has 150k-250k events/hour
MAX_ROWS_PER_HOUR = 500_000      # Upper bound; a sudden spike might mean duplicates
MAX_NULL_RATE = 0.01              # 1% null rate on required fields
MAX_PARSE_ERROR_RATE = 0.001     # 0.1% — more than this means format changed
WARN_UNKNOWN_EVENT_RATE = 0.05   # 5% unknown event types triggers a warning


def check_row_count(records: list[dict], target_hour: int) -> CheckResult:
    """
    Volume check: does this hour have a reasonable number of events?

    Why:
      Too few rows = download failed or returned partial data.
      Too many rows = possible duplicates or wrong file.
      This is the simplest and most effective data quality check.
    """
    count = len(records)

    if count == 0:
        return CheckResult(
            name="row_count",
            status=CheckStatus.FAIL,
            message=f"Zero rows for hour {target_hour:02d} — download likely failed",
            metric=count,
        )
    if count < MIN_ROWS_PER_HOUR:
        return CheckResult(
            name="row_count",
            status=CheckStatus.WARN,
            message=f"Only {count:,} rows (expected >={MIN_ROWS_PER_HOUR:,}) — partial data?",
            metric=count,
        )
    if count > MAX_ROWS_PER_HOUR:
        return CheckResult(
            name="row_count",
            status=CheckStatus.WARN,
            message=f"{count:,} rows exceeds {MAX_ROWS_PER_HOUR:,} — possible duplicates",
            metric=count,
        )
    return CheckResult(
        name="row_count",
        status=CheckStatus.PASS,
        message=f"{count:,} rows — within expected range",
        metric=count,
    )


def check_null_required_fields(records: list[dict]) -> list[CheckResult]:
    """
    Schema check: required fields should rarely be null.

    Why:
      If event_id is null, we can't deduplicate. If repo_name is null,
      we can't aggregate by repo. These fields MUST be present.
    """
    required_fields = ["id", "type", "created_at", "actor_login", "repo_name"]
    results = []

    if not records:
        return results

    for col in required_fields:
        null_count = sum(1 for r in records if r.get(col) is None)
        null_rate = null_count / len(records)

        if null_rate > MAX_NULL_RATE:
            status = CheckStatus.FAIL
            msg = (
                f"{col}: {null_count:,} nulls ({null_rate:.2%}) "
                f"exceeds {MAX_NULL_RATE:.1%} threshold"
            )
        elif null_count > 0:
            status = CheckStatus.WARN
            msg = f"{col}: {null_count:,} nulls ({null_rate:.2%}) — within tolerance"
        else:
            status = CheckStatus.PASS
            msg = f"{col}: no nulls"

        results.append(CheckResult(
            name=f"null_{col}",
            status=status,
            message=msg,
            metric=null_count,
        ))

    return results


def check_event_types(records: list[dict]) -> CheckResult:
    """
    Value check: are event types from the expected set?

    Why:
      GitHub occasionally adds new event types. A few unknown types is fine
      (we just haven't updated our list). But if most events are unknown,
      something is wrong — maybe the JSON format changed.
    """
    if not records:
        return CheckResult(
            name="event_types",
            status=CheckStatus.PASS,
            message="No records to check",
            metric=0,
        )

    known = set(CORE_EVENT_TYPES)
    # Also accept these less common but valid types
    known.update(["PublicEvent", "MemberEvent", "GollumEvent", "SponsorshipEvent"])

    unknown_count = sum(1 for r in records if r.get("type") not in known)
    unknown_rate = unknown_count / len(records)

    if unknown_rate > WARN_UNKNOWN_EVENT_RATE:
        return CheckResult(
            name="event_types",
            status=CheckStatus.WARN,
            message=f"{unknown_count:,} events ({unknown_rate:.2%}) have unknown types",
            metric=unknown_count,
        )
    return CheckResult(
        name="event_types",
        status=CheckStatus.PASS,
        message=f"All event types recognized ({unknown_count} unknown)",
        metric=unknown_count,
    )


def check_timestamp_range(
    records: list[dict],
    target_date: date,
    target_hour: int,
) -> CheckResult:
    """
    Freshness check: are timestamps in the expected range?

    Why:
      If we requested hour 15 of 2024-01-15 but most timestamps are from
      2023, we downloaded the wrong file. This catches mismatched dates
      and timezone issues.
    """
    if not records:
        return CheckResult(
            name="timestamp_range",
            status=CheckStatus.PASS,
            message="No records to check",
            metric=0,
        )

    timestamps = []
    for r in records:
        ts_str = r.get("created_at")
        if ts_str:
            try:
                # GH Archive timestamps are like "2024-01-15T00:10:00Z"
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                timestamps.append(ts)
            except (ValueError, TypeError):
                continue

    if not timestamps:
        return CheckResult(
            name="timestamp_range",
            status=CheckStatus.FAIL,
            message="No parseable timestamps found",
            metric=0,
        )

    expected_start = datetime(
        target_date.year, target_date.month, target_date.day,
        target_hour, 0, 0, tzinfo=timezone.utc,
    )
    expected_end = datetime(
        target_date.year, target_date.month, target_date.day,
        target_hour, 59, 59, tzinfo=timezone.utc,
    )

    out_of_range = sum(
        1 for ts in timestamps if ts < expected_start or ts > expected_end
    )
    out_rate = out_of_range / len(timestamps)

    if out_rate > 0.10:
        return CheckResult(
            name="timestamp_range",
            status=CheckStatus.FAIL,
            message=f"{out_of_range:,} timestamps ({out_rate:.1%}) outside expected hour",
            metric=out_of_range,
        )
    if out_of_range > 0:
        return CheckResult(
            name="timestamp_range",
            status=CheckStatus.WARN,
            message=f"{out_of_range:,} timestamps ({out_rate:.2%}) slightly outside hour boundary",
            metric=out_of_range,
        )
    return CheckResult(
        name="timestamp_range",
        status=CheckStatus.PASS,
        message=f"All {len(timestamps):,} timestamps within expected hour",
        metric=0,
    )


def check_parse_errors(total_records: int, error_count: int) -> CheckResult:
    """
    Parse quality check: how many lines failed to parse?

    Why:
      A few bad lines per file is normal (network glitches, partial writes).
      But if the error rate spikes, the JSON format may have changed, and
      we're silently losing data.
    """
    if total_records == 0 and error_count == 0:
        return CheckResult(
            name="parse_errors",
            status=CheckStatus.PASS,
            message="No data processed",
            metric=0,
        )

    total = total_records + error_count
    error_rate = error_count / total if total > 0 else 0

    if error_rate > MAX_PARSE_ERROR_RATE:
        return CheckResult(
            name="parse_errors",
            status=CheckStatus.FAIL,
            message=(
                f"{error_count:,} parse errors ({error_rate:.3%}) "
                f"exceeds {MAX_PARSE_ERROR_RATE:.1%}"
            ),
            metric=error_count,
        )
    if error_count > 0:
        return CheckResult(
            name="parse_errors",
            status=CheckStatus.WARN,
            message=f"{error_count:,} parse errors ({error_rate:.4%}) — within tolerance",
            metric=error_count,
        )
    return CheckResult(
        name="parse_errors",
        status=CheckStatus.PASS,
        message="Zero parse errors",
        metric=0,
    )


def check_positive_ids(records: list[dict]) -> CheckResult:
    """
    Value check: IDs should be positive integers.

    Why:
      A negative or zero ID usually means the field was parsed incorrectly.
      GitHub IDs are always positive.
    """
    if not records:
        return CheckResult(
            name="positive_ids",
            status=CheckStatus.PASS,
            message="No records to check",
            metric=0,
        )

    bad_count = 0
    for r in records:
        for id_field in ("actor_id", "repo_id"):
            val = r.get(id_field)
            if val is not None and (not isinstance(val, int) or val <= 0):
                bad_count += 1

    if bad_count > 0:
        return CheckResult(
            name="positive_ids",
            status=CheckStatus.WARN,
            message=f"{bad_count:,} records have invalid IDs (non-positive or non-integer)",
            metric=bad_count,
        )
    return CheckResult(
        name="positive_ids",
        status=CheckStatus.PASS,
        message="All IDs are positive integers",
        metric=0,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_quality_checks(
    records: list[dict],
    target_date: date,
    target_hour: int,
    parse_error_count: int = 0,
) -> QualityReport:
    """
    Run all quality checks on one hour of ingested data.

    Args:
        records: List of parsed event dicts (from parse.py)
        target_date: Expected date of the data
        target_hour: Expected hour (0-23)
        parse_error_count: Number of lines that failed JSON parsing

    Returns:
        QualityReport with all check results

    How to use:
        from github_pulse.quality import run_quality_checks
        report = run_quality_checks(records, date(2024, 1, 15), 3)
        print(report.summary())
        if report.failed > 0:
            send_alert(report)
    """
    report = QualityReport(
        target_date=str(target_date),
        target_hour=target_hour,
    )

    # Run checks in order: schema → values → volume → freshness
    report.checks.append(check_row_count(records, target_hour))
    report.checks.extend(check_null_required_fields(records))
    report.checks.append(check_event_types(records))
    report.checks.append(check_timestamp_range(records, target_date, target_hour))
    report.checks.append(check_parse_errors(len(records), parse_error_count))
    report.checks.append(check_positive_ids(records))

    # Log the summary
    logger.info(report.summary())
    for check in report.checks:
        if check.status != CheckStatus.PASS:
            logger.warning("  %s: %s — %s", check.status.value, check.name, check.message)

    return report
