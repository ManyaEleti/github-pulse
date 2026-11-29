"""
Tests for the event parser.

What these tests prove:
  1. A well-formed GH Archive event produces the right flat record
  2. Missing optional fields (org, action) produce None, not crashes
  3. Malformed JSON lines are skipped gracefully, not crash the pipeline
  4. PushEvent extracts payload_size; other events extract action
  5. An empty file returns an empty list
"""

import gzip
import json
from pathlib import Path

from github_pulse.parse import parse_event, parse_file

# --- Fixtures: realistic GH Archive events ---

PUSH_EVENT = {
    "id": "12345",
    "type": "PushEvent",
    "created_at": "2024-01-15T03:22:11Z",
    "actor": {"id": 1001, "login": "octocat"},
    "repo": {"id": 2002, "name": "octocat/hello-world"},
    "org": {"id": 3003, "login": "github"},
    "payload": {"size": 3, "commits": []}
}

WATCH_EVENT = {
    "id": "67890",
    "type": "WatchEvent",
    "created_at": "2024-01-15T04:00:00Z",
    "actor": {"id": 1002, "login": "stargazer"},
    "repo": {"id": 2003, "name": "torvalds/linux"},
    "payload": {"action": "started"}
    # Note: no "org" key — this is common for personal repos
}


class TestParseEvent:
    def test_push_event_extracts_all_fields(self):
        result = parse_event(PUSH_EVENT)
        assert result["id"] == "12345"
        assert result["type"] == "PushEvent"
        assert result["created_at"] == "2024-01-15T03:22:11Z"
        assert result["actor_id"] == 1001
        assert result["actor_login"] == "octocat"
        assert result["repo_id"] == 2002
        assert result["repo_name"] == "octocat/hello-world"
        assert result["org_id"] == 3003
        assert result["org_login"] == "github"
        assert result["payload_size"] == 3
        assert result["action"] is None  # PushEvent has size, not action

    def test_watch_event_extracts_action_no_org(self):
        result = parse_event(WATCH_EVENT)
        assert result["type"] == "WatchEvent"
        assert result["action"] == "started"
        assert result["payload_size"] is None  # Only PushEvent has size
        assert result["org_id"] is None         # No org for personal repos
        assert result["org_login"] is None

    def test_missing_fields_produce_none(self):
        """An event with minimal data shouldn't crash."""
        minimal = {"id": "99", "type": "Unknown"}
        result = parse_event(minimal)
        assert result["id"] == "99"
        assert result["actor_id"] is None
        assert result["repo_name"] is None


class TestParseFile:
    def _write_gz(self, events: list[dict], path: Path) -> Path:
        """Helper: write events as gzipped NDJSON (GH Archive format)."""
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for event in events:
                f.write(json.dumps(event) + "\n")
        return path

    def test_parses_valid_file(self, tmp_path):
        gz = self._write_gz([PUSH_EVENT, WATCH_EVENT], tmp_path / "test.json.gz")
        records = parse_file(gz)
        assert len(records) == 2
        assert records[0]["id"] == "12345"
        assert records[1]["id"] == "67890"

    def test_skips_bad_json_lines(self, tmp_path):
        """Bad lines are skipped, good lines still parsed."""
        gz_path = tmp_path / "mixed.json.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as f:
            f.write(json.dumps(PUSH_EVENT) + "\n")
            f.write("THIS IS NOT JSON\n")
            f.write(json.dumps(WATCH_EVENT) + "\n")

        records = parse_file(gz_path)
        assert len(records) == 2  # bad line skipped, 2 good lines parsed

    def test_empty_file_returns_empty_list(self, tmp_path):
        gz = self._write_gz([], tmp_path / "empty.json.gz")
        records = parse_file(gz)
        assert records == []
