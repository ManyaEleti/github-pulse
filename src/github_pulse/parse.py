"""
Parse GH Archive JSON events into structured records.

What this module does:
  Each GH Archive hourly file is a gzipped series of JSON objects, one per
  line (NDJSON format). Each line is one GitHub event — a push, a star,
  a pull request, etc.

  This module reads those lines and extracts a flat, consistent schema from
  the deeply nested JSON. The raw JSON has 5+ levels of nesting; we flatten
  it to columns that are useful for analysis.

Why flatten:
  Parquet (our storage format) works best with flat or shallow schemas.
  Deeply nested JSON → deeply nested Parquet → painful queries. Flattening
  up front means downstream SQL/dbt can use simple column references.

What we extract from each event:
  - id: unique event ID (string, assigned by GitHub)
  - type: event type (PushEvent, WatchEvent, etc.)
  - created_at: when the event happened (ISO 8601 timestamp)
  - actor_id, actor_login: who triggered the event
  - repo_id, repo_name: which repository (e.g., "torvalds/linux")
  - org_id, org_login: the org, if the repo belongs to one (nullable)
  - action: sub-action like "opened", "closed", "created" (nullable)
  - payload_size: for PushEvent, number of commits; helps gauge activity

What we skip:
  The full payload (commit diffs, PR bodies, issue text). These are huge
  and rarely needed for the kind of analysis this pipeline supports.
  If you need them later, add columns here — the raw .json.gz files are
  kept in data/raw/ for reprocessing.
"""

import gzip
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def parse_event(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Extract a flat record from one raw GH Archive event.

    Args:
        raw: One parsed JSON object from the archive.

    Returns:
        A flat dictionary with our standard schema.
    """
    actor = raw.get("actor") or {}
    repo = raw.get("repo") or {}
    org = raw.get("org") or {}
    payload = raw.get("payload") or {}

    # For PushEvent, payload has a "size" (number of commits).
    # For other events, payload has an "action" (opened, closed, etc.).
    payload_size = payload.get("size") if raw.get("type") == "PushEvent" else None
    action = payload.get("action")

    return {
        "id": raw.get("id"),
        "type": raw.get("type"),
        "created_at": raw.get("created_at"),
        "actor_id": actor.get("id"),
        "actor_login": actor.get("login"),
        "repo_id": repo.get("id"),
        "repo_name": repo.get("name"),
        "org_id": org.get("id"),          # None if no org
        "org_login": org.get("login"),    # None if no org
        "action": action,
        "payload_size": payload_size,
    }


def parse_file(path: Path) -> list[dict[str, Any]]:
    """
    Parse all events from one GH Archive .json.gz file.

    Args:
        path: Path to a .json.gz file.

    Returns:
        List of flat event dictionaries.

    Handles:
        - Malformed JSON lines (logs warning, skips the line)
        - Missing fields (fills with None via parse_event)
    """
    records = []
    errors = 0

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                records.append(parse_event(raw))
            except json.JSONDecodeError:
                errors += 1
                if errors <= 5:
                    logger.warning("Bad JSON at line %d in %s", line_num, path.name)

    if errors:
        logger.warning("Skipped %d bad lines in %s (%.2f%%)",
                       errors, path.name,
                       100 * errors / (len(records) + errors) if records else 0)

    logger.info("Parsed %d events from %s", len(records), path.name)
    return records
