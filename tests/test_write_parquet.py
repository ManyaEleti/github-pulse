"""
Tests for the Parquet writer.

What these tests prove:
  1. Records are written to the correct partition path (dt=.../hr=.../events.parquet)
  2. The Parquet file is readable and contains the right data
  3. Writing the same hour twice overwrites cleanly (idempotent)
  4. Empty records raise ValueError (don't write empty files)
  5. The schema is consistent regardless of data content
"""

from datetime import date

import pyarrow.parquet as pq

from github_pulse.write_parquet import write_hour

SAMPLE_RECORDS = [
    {
        "id": "111",
        "type": "PushEvent",
        "created_at": "2024-01-15T03:00:00Z",
        "actor_id": 1001,
        "actor_login": "octocat",
        "repo_id": 2002,
        "repo_name": "octocat/hello-world",
        "org_id": None,
        "org_login": None,
        "action": None,
        "payload_size": 5,
    },
    {
        "id": "222",
        "type": "WatchEvent",
        "created_at": "2024-01-15T03:01:00Z",
        "actor_id": 1002,
        "actor_login": "stargazer",
        "repo_id": 2003,
        "repo_name": "torvalds/linux",
        "org_id": None,
        "org_login": None,
        "action": "started",
        "payload_size": None,
    },
]


class TestWriteHour:
    def test_writes_to_correct_partition(self, tmp_path):
        dt = date(2024, 1, 15)
        path = write_hour(SAMPLE_RECORDS, dt, 3, output_dir=tmp_path)

        # Check partition path
        assert path == tmp_path / "dt=2024-01-15" / "hr=03" / "events.parquet"
        assert path.exists()

    def test_parquet_is_readable_with_correct_data(self, tmp_path):
        dt = date(2024, 1, 15)
        path = write_hour(SAMPLE_RECORDS, dt, 3, output_dir=tmp_path)

        # Read it back
        table = pq.read_table(path)
        assert table.num_rows == 2
        assert table.column("id").to_pylist() == ["111", "222"]
        assert table.column("type").to_pylist() == ["PushEvent", "WatchEvent"]
        assert table.column("payload_size").to_pylist() == [5, None]

    def test_idempotent_overwrite(self, tmp_path):
        """Writing the same hour twice should overwrite, not duplicate."""
        dt = date(2024, 1, 15)
        path1 = write_hour(SAMPLE_RECORDS, dt, 3, output_dir=tmp_path)
        path2 = write_hour(SAMPLE_RECORDS, dt, 3, output_dir=tmp_path)

        assert path1 == path2
        table = pq.read_table(path2)
        assert table.num_rows == 2  # Not 4

    def test_empty_records_raises(self, tmp_path):
        """Don't write empty Parquet files — that hides data gaps."""
        import pytest
        with pytest.raises(ValueError, match="No records"):
            write_hour([], date(2024, 1, 15), 3, output_dir=tmp_path)

    def test_schema_consistency(self, tmp_path):
        """Schema should match our defined schema regardless of data."""
        dt = date(2024, 1, 15)
        path = write_hour(SAMPLE_RECORDS, dt, 0, output_dir=tmp_path)
        table = pq.read_table(path)

        expected_columns = [
            "id", "type", "created_at", "actor_id", "actor_login",
            "repo_id", "repo_name", "org_id", "org_login", "action", "payload_size",
        ]
        assert table.column_names == expected_columns
