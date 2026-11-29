"""
Tests for the download module.

What these tests prove:
  1. Invalid hour raises ValueError
  2. If the file already exists, download is skipped (idempotent)

Note: We don't test actual HTTP downloads in unit tests — that would
make tests slow and flaky (network dependent). Integration tests
against real GH Archive URLs belong in a separate test suite.
"""

from datetime import date

import pytest

from github_pulse.download import download_hour


class TestDownloadHour:
    def test_invalid_hour_raises(self):
        with pytest.raises(ValueError, match="Hour must be 0-23"):
            download_hour(date(2024, 1, 15), 25)

        with pytest.raises(ValueError, match="Hour must be 0-23"):
            download_hour(date(2024, 1, 15), -1)

    def test_skips_existing_file(self, tmp_path):
        """If the .json.gz already exists, don't re-download."""
        existing = tmp_path / "2024-01-15-3.json.gz"
        existing.write_bytes(b"fake data")

        # Should return immediately without hitting the network
        result = download_hour(date(2024, 1, 15), 3, output_dir=tmp_path)
        assert result == existing
