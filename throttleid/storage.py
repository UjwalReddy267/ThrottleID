"""SQLite schema and accessors for sessions, tests, events and metrics."""
from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DB = DATA_DIR / "throttleid.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY, started_at TEXT, ended_at TEXT, status TEXT,
  power_plan TEXT, ambient_c REAL, on_ac INTEGER, notes TEXT,
  abort_requested INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS tests(
  id INTEGER PRIMARY KEY, session_id INTEGER REFERENCES sessions(id), kind TEXT,
  started_at TEXT, ended_at TEXT, status TEXT, stop_reason TEXT, csv_path TEXT, score REAL,
  label TEXT);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, test_id INTEGER REFERENCES tests(id), t_s REAL,
  kind TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS metrics(
  test_id INTEGER REFERENCES tests(id), name TEXT, value REAL, unit TEXT,
  PRIMARY KEY(test_id, name));
CREATE TABLE IF NOT EXISTS commands(
  id INTEGER PRIMARY KEY, session_id INTEGER, created_at TEXT, cmd TEXT, arg TEXT,
  consumed_at TEXT);
CREATE INDEX IF NOT EXISTS idx_commands_session ON commands(session_id, consumed_at);
CREATE INDEX IF NOT EXISTS idx_tests_session ON tests(session_id);
CREATE INDEX IF NOT EXISTS idx_events_test ON events(test_id);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def rel_path(p: str | Path, data_dir: Path = DATA_DIR) -> str:
    """Path relative to data_dir (posix separators); unchanged if outside it."""
    p = Path(p)
    try:
        return p.resolve().relative_to(Path(data_dir).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def abs_path(rel: str | Path, data_dir: Path = DATA_DIR) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(data_dir) / p


def _dict_factory(cur: sqlite3.Cursor, row: tuple) -> dict[str, Any]:
    return {d[0]: v for d, v in zip(cur.description, row)}


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DEFAULT_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
    conn.row_factory = _dict_factory
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Idempotent upgrades for databases created by older versions."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tests)").fetchall()}
    if "label" not in cols:
        try:
            conn.execute("ALTER TABLE tests ADD COLUMN label TEXT")
        except sqlite3.OperationalError:  # another process migrated first
            pass


def _insert(conn: sqlite3.Connection, sql: str, args: tuple) -> int:
    cur = conn.execute(sql, args)
    conn.commit()
    return int(cur.lastrowid)


def create_session(conn: sqlite3.Connection, power_plan: str | None = None,
                   ambient_c: float | None = None, on_ac: bool | None = None,
                   notes: str | None = None) -> int:
    return _insert(conn, "INSERT INTO sessions(started_at,status,power_plan,ambient_c,on_ac,notes)"
                   " VALUES(?,?,?,?,?,?)",
                   (now_iso(), "running", power_plan, ambient_c,
                    None if on_ac is None else int(on_ac), notes))


def finish_session(conn: sqlite3.Connection, session_id: int, status: str = "done") -> None:
    conn.execute("UPDATE sessions SET ended_at=?, status=? WHERE id=?",
                 (now_iso(), status, session_id))
    conn.commit()


def create_test(conn: sqlite3.Connection, session_id: int, kind: str,
                csv_path: str | None = None, label: str | None = None) -> int:
    return _insert(conn, "INSERT INTO tests(session_id,kind,started_at,status,csv_path,label)"
                   " VALUES(?,?,?,?,?,?)", (session_id, kind, now_iso(), "running", csv_path, label))


def finish_test(conn: sqlite3.Connection, test_id: int, status: str = "done",
                stop_reason: str | None = None, score: float | None = None) -> None:
    conn.execute("UPDATE tests SET ended_at=?, status=?, stop_reason=?, score=? WHERE id=?",
                 (now_iso(), status, stop_reason, score, test_id))
    conn.commit()


def add_event(conn: sqlite3.Connection, test_id: int, t_s: float, kind: str,
              message: str = "") -> int:
    return _insert(conn, "INSERT INTO events(test_id,t_s,kind,message) VALUES(?,?,?,?)",
                   (test_id, t_s, kind, message))


def set_metrics(conn: sqlite3.Connection, test_id: int,
                metrics: dict[str, tuple[float | None, str]]) -> None:
    conn.executemany("INSERT OR REPLACE INTO metrics(test_id,name,value,unit) VALUES(?,?,?,?)",
                     [(test_id, n, v, u) for n, (v, u) in metrics.items()])
    conn.commit()


def request_abort(conn: sqlite3.Connection, session_id: int) -> None:
    conn.execute("UPDATE sessions SET abort_requested=1 WHERE id=?", (session_id,))
    conn.commit()


def abort_requested(conn: sqlite3.Connection, session_id: int) -> bool:
    row = conn.execute("SELECT abort_requested FROM sessions WHERE id=?",
                       (session_id,)).fetchone()
    return bool(row and row["abort_requested"])


COMMANDS = ("game", "finish", "mark_start", "mark_end", "end_game")


def send_command(conn: sqlite3.Connection, session_id: int, cmd: str, arg: str | None = None) -> int:
    """Queue a page -> runner command (``game`` arg = game name). Returns the command id."""
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}; expected one of {COMMANDS}")
    return _insert(conn, "INSERT INTO commands(session_id,created_at,cmd,arg) VALUES(?,?,?,?)",
                   (session_id, now_iso(), cmd, arg))


def pop_command(conn: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    """Oldest unconsumed command of the session (marked consumed), or None."""
    cur = conn.execute(
        "UPDATE commands SET consumed_at=? WHERE id=(SELECT id FROM commands WHERE session_id=?"
        " AND consumed_at IS NULL ORDER BY id LIMIT 1) RETURNING *", (now_iso(), session_id))
    row = cur.fetchone()
    conn.commit()
    return row


def list_sessions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return conn.execute("SELECT * FROM sessions ORDER BY started_at DESC, id DESC").fetchall()


def delete_session(conn: sqlite3.Connection, session_id: int,
                   data_dir: str | Path | None = DATA_DIR) -> None:
    """Remove a session and all its tests, events, metrics and commands; with ``data_dir`` also
    delete its folder ``runs/<id>`` (CSVs, log, status). The caller must make sure it is not running."""
    sid = int(session_id)
    tests = "SELECT id FROM tests WHERE session_id=?"
    with conn:
        conn.execute(f"DELETE FROM events WHERE test_id IN ({tests})", (sid,))
        conn.execute(f"DELETE FROM metrics WHERE test_id IN ({tests})", (sid,))
        conn.execute("DELETE FROM tests WHERE session_id=?", (sid,))
        conn.execute("DELETE FROM commands WHERE session_id=?", (sid,))
        conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
    if data_dir is not None:
        run_dir = Path(data_dir) / "runs" / str(sid)
        if run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)


def get_session(conn: sqlite3.Connection, session_id: int) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()


def get_tests(conn: sqlite3.Connection, session_id: int) -> list[dict[str, Any]]:
    return conn.execute("SELECT * FROM tests WHERE session_id=? ORDER BY id",
                        (session_id,)).fetchall()


def get_events(conn: sqlite3.Connection, test_id: int) -> list[dict[str, Any]]:
    return conn.execute("SELECT * FROM events WHERE test_id=? ORDER BY id",
                        (test_id,)).fetchall()


def get_metrics(conn: sqlite3.Connection, test_id: int) -> dict[str, dict[str, Any]]:
    rows = conn.execute("SELECT name,value,unit FROM metrics WHERE test_id=? ORDER BY name",
                        (test_id,)).fetchall()
    return {r["name"]: {"value": r["value"], "unit": r["unit"]} for r in rows}


def metric_history(conn: sqlite3.Connection, name: str, kind: str) -> list[dict[str, Any]]:
    """Rows (session_id, test_id, started_at, value) for one metric, oldest first."""
    return conn.execute(
        "SELECT t.session_id AS session_id, t.id AS test_id, t.started_at AS started_at,"
        " m.value AS value FROM metrics m JOIN tests t ON t.id=m.test_id"
        " WHERE m.name=? AND t.kind=? ORDER BY t.started_at, t.id", (name, kind)).fetchall()
