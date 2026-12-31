"""Server-side feed registry — the persistent list of feeds the server
should sync periodically.

Self-hoster's S2/S4 finding: feeds historically lived in `~/.amperstand/state.json`
on whichever client ran `amperstand feed add`. A laptop's `feed add` never
reached the droplet that actually ran the sync timer, so adding feeds was
*always* an SSH-into-the-server task. This module makes the server the single
source of truth: every client (laptop CLI, bot, the web UI later) talks to
`POST /feeds`; `amperstand-feed-sync.timer` pulls the list from the same table.

Shape mirrors `capture_jobs.JobStore` — one SQLite file under the data dir,
write-locked from Python, schema versioned for future migrations.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from amperstand_core.store.ids import new_id

_SCHEMA_VERSION = 1

_INIT_SQL = """
CREATE TABLE IF NOT EXISTS feeds (
    id           TEXT PRIMARY KEY,
    url          TEXT NOT NULL UNIQUE,
    name         TEXT,
    tags         TEXT NOT NULL DEFAULT '[]',
    enabled      INTEGER NOT NULL DEFAULT 1,
    created_at   TEXT NOT NULL,
    last_sync_at TEXT,
    last_status  TEXT,
    last_error   TEXT,
    last_new_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_feeds_enabled
    ON feeds(enabled);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Entry pages no fetch route could read: a bot check, a missing page, or a
-- page the headless browser was started for without result. A sync leaves
-- them alone until next_attempt_at, so a blocked post doesn't start Chromium
-- at every run of the sync timer.
CREATE TABLE IF NOT EXISTS entry_failures (
    url             TEXT PRIMARY KEY,
    failures        INTEGER NOT NULL,
    last_error      TEXT,
    next_attempt_at TEXT NOT NULL
);
"""

# Backoff for entry_failures: 2 h after the first failure, doubling to a week.
_ENTRY_BACKOFF_BASE_S = 2 * 3600
_ENTRY_BACKOFF_CAP_S = 7 * 24 * 3600


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class FeedRegistry:
    """SQLite-backed persistent feed list. Thread-safe for our single-process
    deployment via a write lock; reads use short-lived connections."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(_INIT_SQL)
            if "last_new_at" not in {r["name"] for r in conn.execute("PRAGMA table_info(feeds)")}:
                conn.execute("ALTER TABLE feeds ADD COLUMN last_new_at TEXT")
            row = conn.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES('schema_version', ?)",
                    (str(_SCHEMA_VERSION),),
                )

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    # ── writes ──────────────────────────────────────────────────────

    def add(
        self,
        url: str,
        *,
        name: str | None = None,
        tags: list[str] | None = None,
    ) -> dict:
        """Add a feed. Idempotent on URL — re-adding returns the existing row
        with any name/tags merged in. Returns the row."""
        with self._write_lock, self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM feeds WHERE url = ?", (url,),
            ).fetchone()
            if existing:
                merged_tags = sorted(
                    set(json.loads(existing["tags"]) or []) | set(tags or [])
                )
                conn.execute(
                    "UPDATE feeds SET name = COALESCE(?, name), tags = ? WHERE id = ?",
                    (name, json.dumps(merged_tags), existing["id"]),
                )
                return self.get(existing["id"])
            fid = new_id()
            conn.execute(
                "INSERT INTO feeds(id, url, name, tags, enabled, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (fid, url, name, json.dumps(sorted(set(tags or []))), _now()),
            )
            return self.get(fid)

    def remove(self, feed_id: str) -> bool:
        """Delete by id. Returns True if a row was actually removed."""
        with self._write_lock, self._conn() as conn:
            cur = conn.execute("DELETE FROM feeds WHERE id = ?", (feed_id,))
            return cur.rowcount > 0

    def set_enabled(self, feed_id: str, enabled: bool) -> bool:
        with self._write_lock, self._conn() as conn:
            cur = conn.execute(
                "UPDATE feeds SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, feed_id),
            )
            return cur.rowcount > 0

    def record_sync(
        self,
        feed_id: str,
        *,
        status: str,
        error: str | None = None,
        new: int = 0,
    ) -> None:
        """`new`: how many entries this sync added to the vault."""
        now = _now()
        with self._write_lock, self._conn() as conn:
            conn.execute(
                "UPDATE feeds SET last_sync_at = ?, last_status = ?, last_error = ?, "
                "last_new_at = COALESCE(?, last_new_at) WHERE id = ?",
                (now, status, (error or None) and error[:1000], now if new else None, feed_id),
            )

    # ── reads ───────────────────────────────────────────────────────

    def get(self, feed_id: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM feeds WHERE id = ?", (feed_id,),
            ).fetchone()
            return _row_to_dict(row) if row else None

    def get_by_url(self, url: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM feeds WHERE url = ?", (url,),
            ).fetchone()
            return _row_to_dict(row) if row else None

    def list(self, *, enabled_only: bool = False) -> list[dict]:
        with self._conn() as conn:
            if enabled_only:
                rows = conn.execute(
                    "SELECT * FROM feeds WHERE enabled = 1 "
                    "ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feeds ORDER BY created_at ASC"
                ).fetchall()
            return [_row_to_dict(r) for r in rows]

    # ── entry pages that keep failing ───────────────────────────────

    def entry_retry_at(self, url: str) -> str | None:
        """When a failed entry page may be fetched again, or None if it may
        be fetched now."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT next_attempt_at FROM entry_failures WHERE url = ?", (url,),
            ).fetchone()
        if row is None or row["next_attempt_at"] <= _now():
            return None
        return row["next_attempt_at"]

    def record_entry_failure(self, url: str, error: str) -> str:
        """Count one more failure for an entry page. Returns when it may be
        fetched again."""
        with self._write_lock, self._conn() as conn:
            row = conn.execute(
                "SELECT failures FROM entry_failures WHERE url = ?", (url,),
            ).fetchone()
            failures = (int(row["failures"]) if row else 0) + 1
            delay = min(_ENTRY_BACKOFF_BASE_S * 2 ** (failures - 1), _ENTRY_BACKOFF_CAP_S)
            next_at = (
                datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=delay)
            ).isoformat().replace("+00:00", "Z")
            conn.execute(
                "INSERT INTO entry_failures(url, failures, last_error, next_attempt_at)"
                " VALUES (?, ?, ?, ?)"
                " ON CONFLICT(url) DO UPDATE SET failures = excluded.failures,"
                " last_error = excluded.last_error,"
                " next_attempt_at = excluded.next_attempt_at",
                (url, failures, error[:1000], next_at),
            )
        return next_at

    def clear_entry_failure(self, url: str) -> None:
        with self._write_lock, self._conn() as conn:
            conn.execute("DELETE FROM entry_failures WHERE url = ?", (url,))


def _row_to_dict(row: Any) -> dict:
    """Convert a sqlite Row to a plain dict + parse the tags JSON."""
    d = dict(row)
    try:
        d["tags"] = json.loads(d.get("tags") or "[]")
    except (json.JSONDecodeError, TypeError):
        d["tags"] = []
    d["enabled"] = bool(d.get("enabled"))
    return d
