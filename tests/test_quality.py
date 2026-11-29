"""
Tests for the data quality module.

What we test:
  - Each check correctly identifies PASS, WARN, and FAIL conditions
  - The overall report correctly summarizes check results
  - Edge cases: empty data, all nulls, boundary values
"""

from datetime import date

from github_pulse.quality import (
    CheckStatus,
    check_event_types,
    check_null_required_fields,
    check_parse_errors,
    check_positive_ids,
    check_row_count,
    check_timestamp_range,
    run_quality_checks,
)


def _make_record(**overrides):
    """Helper: create a valid event record with optional overrides."""
    base = {
        "id": "12345",
        "type": "PushEvent",
        "created_at": "2024-01-15T03:30:00Z",
        "actor_id": 100,
        "actor_login": "alice",
        "repo_id": 1000,
        "repo_name": "alice/hello",
        "org_id": None,
        "org_login": None,
        "action": "created",
        "payload_size": 3,
    }
    base.update(overrides)
    return base


def _make_records(n, **overrides):
    """Helper: create n valid records."""
    return [_make_record(id=str(i), **overrides) for i in range(n)]


# ---- Row count checks ----

class TestCheckRowCount:
    def test_zero_rows_fails(self):
        result = check_row_count([], 3)
        assert result.status == CheckStatus.FAIL
        assert result.metric == 0

    def test_low_rows_warns(self):
        records = _make_records(100)
        result = check_row_count(records, 3)
        assert result.status == CheckStatus.WARN

    def test_normal_rows_pass(self):
        records = _make_records(150_000)
        result = check_row_count(records, 3)
        assert result.status == CheckStatus.PASS

    def test_high_rows_warns(self):
        records = _make_records(600_000)
        result = check_row_count(records, 3)
        assert result.status == CheckStatus.WARN


# ---- Null field checks ----

class TestCheckNullFields:
    def test_no_nulls_all_pass(self):
        records = _make_records(100)
        results = check_null_required_fields(records)
        assert all(r.status == CheckStatus.PASS for r in results)

    def test_some_nulls_warn(self):
        # 1 null out of 1000 = 0.1%, below 1% threshold → WARN
        records = _make_records(1000)
        records[0]["id"] = None
        results = check_null_required_fields(records)
        id_check = [r for r in results if r.name == "null_id"][0]
        assert id_check.status == CheckStatus.WARN
        assert id_check.metric == 1

    def test_many_nulls_fail(self):
        # 50 nulls out of 100 = 50%, above 1% threshold → FAIL
        records = _make_records(100)
        for r in records[:50]:
            r["actor_login"] = None
        results = check_null_required_fields(records)
        login_check = [r for r in results if r.name == "null_actor_login"][0]
        assert login_check.status == CheckStatus.FAIL

    def test_empty_records_no_checks(self):
        results = check_null_required_fields([])
        assert results == []


# ---- Event type checks ----

class TestCheckEventTypes:
    def test_known_types_pass(self):
        records = _make_records(100, type="PushEvent")
        result = check_event_types(records)
        assert result.status == CheckStatus.PASS

    def test_some_unknown_pass(self):
        # A few unknown types is fine (below 5%)
        records = _make_records(100, type="PushEvent")
        records[0]["type"] = "NewEventType2025"
        result = check_event_types(records)
        assert result.status == CheckStatus.PASS

    def test_many_unknown_warn(self):
        # 10 out of 100 = 10% unknown → WARN
        records = _make_records(100, type="PushEvent")
        for r in records[:10]:
            r["type"] = "WeirdEvent"
        result = check_event_types(records)
        assert result.status == CheckStatus.WARN


# ---- Timestamp range checks ----

class TestCheckTimestampRange:
    def test_matching_timestamps_pass(self):
        records = _make_records(100, created_at="2024-01-15T03:30:00Z")
        result = check_timestamp_range(records, date(2024, 1, 15), 3)
        assert result.status == CheckStatus.PASS

    def test_wrong_date_fails(self):
        # All timestamps from Jan 14, but we expect Jan 15
        records = _make_records(100, created_at="2024-01-14T03:30:00Z")
        result = check_timestamp_range(records, date(2024, 1, 15), 3)
        assert result.status == CheckStatus.FAIL

    def test_wrong_hour_fails(self):
        # All timestamps from hour 5, but we expect hour 3
        records = _make_records(100, created_at="2024-01-15T05:30:00Z")
        result = check_timestamp_range(records, date(2024, 1, 15), 3)
        assert result.status == CheckStatus.FAIL


# ---- Parse error checks ----

class TestCheckParseErrors:
    def test_zero_errors_pass(self):
        result = check_parse_errors(100_000, 0)
        assert result.status == CheckStatus.PASS

    def test_few_errors_warn(self):
        # 5 errors out of 100,000 = 0.005%, below 0.1% → WARN
        result = check_parse_errors(100_000, 5)
        assert result.status == CheckStatus.WARN

    def test_many_errors_fail(self):
        # 500 errors out of 100,000 = 0.5%, above 0.1% → FAIL
        result = check_parse_errors(100_000, 500)
        assert result.status == CheckStatus.FAIL


# ---- Positive IDs checks ----

class TestCheckPositiveIds:
    def test_valid_ids_pass(self):
        records = _make_records(100)
        result = check_positive_ids(records)
        assert result.status == CheckStatus.PASS

    def test_negative_id_warns(self):
        records = _make_records(100)
        records[0]["actor_id"] = -1
        result = check_positive_ids(records)
        assert result.status == CheckStatus.WARN


# ---- Full report ----

class TestQualityReport:
    def test_all_pass_report(self):
        records = _make_records(150_000, created_at="2024-01-15T03:30:00Z")
        report = run_quality_checks(records, date(2024, 1, 15), 3)
        assert report.overall_status == CheckStatus.PASS
        assert report.failed == 0

    def test_report_summary_contains_date(self):
        records = _make_records(150_000, created_at="2024-01-15T03:30:00Z")
        report = run_quality_checks(records, date(2024, 1, 15), 3)
        assert "2024-01-15" in report.summary()

    def test_report_to_dict(self):
        records = _make_records(100, created_at="2024-01-15T03:30:00Z")
        report = run_quality_checks(records, date(2024, 1, 15), 3)
        d = report.to_dict()
        assert "target_date" in d
        assert "checks" in d
        assert isinstance(d["checks"], list)

    def test_empty_data_report(self):
        report = run_quality_checks([], date(2024, 1, 15), 3)
        assert report.failed > 0  # zero rows should fail
