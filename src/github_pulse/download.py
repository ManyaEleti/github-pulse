"""
Download GH Archive hourly dumps.

What this module does:
  GH Archive (https://www.gharchive.org/) publishes one gzipped JSON file
  per hour containing every public event on GitHub during that hour.
  Each file is 50-200 MB compressed, containing 100K-400K events.

  This module downloads a single hour's file to our raw data directory.

How it works:
  1. Build the URL from date + hour (e.g., 2024-01-15-3.json.gz)
  2. Stream-download to a temp file (so a crash doesn't leave a partial file)
  3. Atomically move the temp file to the final location
  4. Skip the download if the file already exists (idempotent)

Why streaming download:
  These files are 50-200 MB. Loading the whole thing into memory would
  waste RAM. Streaming writes chunks to disk as they arrive.

Why atomic writes (temp file + rename):
  If the process crashes mid-download, we don't want a half-written file
  sitting in the raw directory. The next run would see it and think the
  download succeeded. Writing to a temp location first, then renaming,
  means the file either fully exists or doesn't — never partially.
"""

import logging
from datetime import date
from pathlib import Path

import requests

from github_pulse.config import GH_ARCHIVE_URL_TEMPLATE, RAW_DATA_DIR, TEMP_DIR

logger = logging.getLogger(__name__)


def download_hour(dt: date, hour: int, output_dir: Path | None = None) -> Path:
    """
    Download one hour of GH Archive data.

    Args:
        dt: The date to download (e.g., date(2024, 1, 15))
        hour: The hour (0-23)
        output_dir: Where to save. Defaults to RAW_DATA_DIR from config.

    Returns:
        Path to the downloaded .json.gz file.

    Raises:
        ValueError: If hour is not 0-23.
        requests.HTTPError: If the download fails (e.g., 404 for future dates).
    """
    if not 0 <= hour <= 23:
        raise ValueError(f"Hour must be 0-23, got {hour}")

    output_dir = output_dir or RAW_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build filename and URL
    date_str = dt.strftime("%Y-%m-%d")
    filename = f"{date_str}-{hour}.json.gz"
    final_path = output_dir / filename

    # Idempotent: skip if already downloaded
    if final_path.exists():
        logger.info("Already exists, skipping: %s", final_path)
        return final_path

    url = GH_ARCHIVE_URL_TEMPLATE.format(date=date_str, hour=hour)
    logger.info("Downloading %s", url)

    # Stream download to temp file, then atomic rename
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = TEMP_DIR / f"{filename}.partial"

    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()

        bytes_written = 0
        with open(temp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bytes_written += len(chunk)

        # Atomic move from temp to final location
        temp_path.rename(final_path)
        logger.info("Downloaded %s (%.1f MB)", filename, bytes_written / 1_048_576)
        return final_path

    except Exception:
        # Clean up partial file on any failure
        if temp_path.exists():
            temp_path.unlink()
        raise


def download_range(start_date: date, end_date: date, hours: range | None = None,
                   output_dir: Path | None = None) -> list[Path]:
    """
    Download multiple hours of GH Archive data.

    Args:
        start_date: First date (inclusive).
        end_date: Last date (inclusive).
        hours: Which hours to download (default: all 24).
        output_dir: Where to save.

    Returns:
        List of paths to downloaded files.
    """
    from datetime import timedelta

    hours = hours if hours is not None else range(24)
    paths = []
    current = start_date

    while current <= end_date:
        for h in hours:
            try:
                path = download_hour(current, h, output_dir)
                paths.append(path)
            except requests.HTTPError as e:
                logger.warning("Failed to download %s hour %d: %s", current, h, e)
        current += timedelta(days=1)

    return paths
