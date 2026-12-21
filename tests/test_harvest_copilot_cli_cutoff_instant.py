from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta

from skillopt_sleep.harvest_copilot_cli import harvest_copilot_cli

_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    cwd TEXT,
    repository TEXT,
    branch TEXT,
    summary TEXT,
    created_at TEXT,
    updated_at TEXT,
    host_type TEXT
);
CREATE TABLE turns (
    id INTEGER PRIMARY KEY,
    session_id TEXT,
    turn_index INTEGER,
    user_message TEXT,
    assistant_response TEXT,
    timestamp TEXT
);
CREATE TABLE session_files (
    session_id TEXT,
    file_path TEXT,
    tool_name TEXT
);
"""

_CUTOFF = "2026-06-12T09:00:00"


def _store(tmp_path, sessions):
    path = os.path.join(str(tmp_path), "session-store.db")
    con = sqlite3.connect(path)
    con.executescript(_SCHEMA)
    for sid, updated_at in sessions:
        # Start the session an hour before it ended so it is not mistaken for a
        # sub-3-second programmatic session.
        started = datetime.fromisoformat(updated_at.replace(" ", "T")) - timedelta(hours=1)
        con.execute(
            "INSERT INTO sessions (id, cwd, repository, branch, created_at, updated_at) "
            "VALUES (?, ?, '', '', ?, ?)",
            (sid, "/synthetic/project", started.strftime("%Y-%m-%d %H:%M:%S"), updated_at),
        )
        con.execute(
            "INSERT INTO turns (session_id, turn_index, user_message, assistant_response, timestamp) "
            "VALUES (?, 0, ?, 'synthetic answer', ?)",
            (sid, f"synthetic task for {sid}", updated_at),
        )
    con.commit()
    con.close()
    return path


def _ids(path):
    return [d.session_id for d in harvest_copilot_cli(path, scope="all", since_iso=_CUTOFF)]


def test_session_ended_earlier_on_cutoff_day_is_excluded(tmp_path) -> None:
    # Same calendar day as the cutoff, but ended an hour before it: the
    # day-only SQL comparison kept it on every run.
    path = _store(tmp_path, [("early", "2026-06-12 08:00:00")])
    assert _ids(path) == []


def test_session_ended_after_cutoff_on_same_day_is_included(tmp_path) -> None:
    path = _store(tmp_path, [("late", "2026-06-12 10:00:00")])
    assert _ids(path) == ["late"]


def test_session_ended_exactly_at_cutoff_is_included(tmp_path) -> None:
    path = _store(tmp_path, [("exact", "2026-06-12 09:00:00")])
    assert _ids(path) == ["exact"]


def test_instant_cutoff_keeps_later_days_and_drops_earlier_days(tmp_path) -> None:
    # Guard: sessions on other calendar days keep their existing behavior.
    path = _store(
        tmp_path,
        [
            ("day_before", "2026-06-11 23:59:00"),
            ("day_after", "2026-06-13 00:01:00"),
        ],
    )
    assert _ids(path) == ["day_after"]


def test_no_cutoff_keeps_every_session(tmp_path) -> None:
    # Guard: without since_iso nothing is filtered by time.
    path = _store(tmp_path, [("a", "2026-06-12 08:00:00"), ("b", "2026-01-01 08:00:00")])
    ids = [d.session_id for d in harvest_copilot_cli(path, scope="all")]
    assert sorted(ids) == ["a", "b"]
