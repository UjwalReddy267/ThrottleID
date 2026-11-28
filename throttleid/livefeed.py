"""Live data sources for the dashboard (no UI): CSV tail, HWiNFO monitor, session helpers.

Both sources expose the same interface:
    poll() -> DataFrame of rows that are new since the previous call
    frame  -> accumulated DataFrame (unique column names + ``t_s``), capped
    dropped -> number of rows trimmed from the front of ``frame`` so far
"""
from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .hwinfo_sm import DEFAULT_MAPPING, HWiNFONotAvailable, HWiNFOReader, unique_columns

ENCODING = "windows-1252"
CSV_MAX_ROWS = 4 * 3600
MONITOR_MAX_ROWS = 3600
_FLAGS = {"Yes": 1.0, "No": 0.0}


class _Accumulator:
    """Shared row accumulation: list of chunks, lazily concatenated, capped from the front."""

    def __init__(self, max_rows: int) -> None:
        self.max_rows = max_rows
        self.dropped = 0
        self._chunks: list[pd.DataFrame] = []
        self._frame: pd.DataFrame | None = None
        self.columns: list[str] = []

    def _add(self, new: pd.DataFrame) -> None:
        if new.empty:
            return
        self._chunks.append(new)
        self._frame = None

    @property
    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            if self._chunks:
                df = self._chunks[0] if len(self._chunks) == 1 else pd.concat(self._chunks, ignore_index=True)
                if len(df) > self.max_rows:
                    cut = len(df) - self.max_rows
                    self.dropped += cut
                    df = df.iloc[cut:]
                df = df.reset_index(drop=True)
                self._chunks = [df]
            else:
                df = pd.DataFrame(columns=self.columns + ["t_s"] if self.columns else ["t_s"])
            self._frame = df
        return self._frame


def parse_timestamp(date: str, time_: str) -> datetime:
    """HWiNFO 'd.m.yyyy' + 'H:M:S.fff' (nothing zero-padded except ms) -> datetime."""
    d, m, y = (int(x) for x in date.strip().split("."))
    hms, _, frac = time_.strip().partition(".")
    h, mi, s = (int(x) for x in hms.split(":"))
    micro = int(frac.ljust(6, "0")[:6]) if frac else 0
    return datetime(y, m, d, h, mi, s, micro)


class CsvTail(_Accumulator):
    """Incremental reader of a growing HWiNFO-format CSV (never re-reads old bytes)."""

    def __init__(self, path: str | Path, max_rows: int = CSV_MAX_ROWS) -> None:
        super().__init__(max_rows)
        self.path = Path(path)
        self._offset = 0
        self._ncols = 0
        self._t0: datetime | None = None
        self._header_done = False

    def _read_new_lines(self) -> list[bytes]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self._offset:  # file replaced/truncated: start over
            self.__init__(self.path, self.max_rows)  # type: ignore[misc]
            size = self.path.stat().st_size
        if size == self._offset:
            return []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read(size - self._offset)
        except OSError:
            return []
        end = chunk.rfind(b"\n")
        if end < 0:  # no complete line yet
            return []
        self._offset += end + 1
        return chunk[: end + 1].splitlines()

    def _parse_header(self, line: bytes) -> bool:
        text = line.decode(ENCODING, errors="replace")
        cells = next(csv.reader(io.StringIO(text)), [])
        while cells and cells[-1] == "":
            cells.pop()
        if len(cells) < 3 or cells[0] != "Date":
            return False
        raw = cells[2:]
        self._ncols = len(cells)
        self.columns = unique_columns(raw)
        self._header_done = True
        return True

    def poll(self) -> pd.DataFrame:
        lines = self._read_new_lines()
        rows: list[list[str]] = []
        stamps: list[datetime] = []
        for line in lines:
            if not line.strip():
                continue
            if not self._header_done:
                self._parse_header(line)
                continue
            if line.startswith(b",,") or line.startswith(b"Date,"):  # footer
                continue
            text = line.decode(ENCODING, errors="replace")
            cells = text.split(",")
            if len(cells) < 3:
                continue
            try:
                stamps.append(parse_timestamp(cells[0], cells[1]))
            except ValueError:
                continue
            vals = cells[2:2 + len(self.columns)]
            vals += [""] * (len(self.columns) - len(vals))
            rows.append([_FLAGS.get(v, v) for v in vals])
        if not rows:
            return pd.DataFrame(columns=self.columns + ["t_s"] if self.columns else ["t_s"])
        if self._t0 is None:
            self._t0 = stamps[0]
        df = pd.DataFrame(rows, columns=self.columns)
        df = df.apply(pd.to_numeric, errors="coerce").astype(float)
        df["t_s"] = [(s - self._t0).total_seconds() for s in stamps]
        self._add(df)
        return df


class HwinfoMonitor(_Accumulator):
    """Samples HWiNFO shared memory; one row per poll_time change, nothing is recorded to disk."""

    def __init__(self, mapping: str = DEFAULT_MAPPING, max_rows: int = MONITOR_MAX_ROWS) -> None:
        super().__init__(max_rows)
        self.reader = HWiNFOReader(mapping, rtss=mapping == DEFAULT_MAPPING)
        self.error: str | None = "not read yet"
        self._t0: float | None = None
        self._last_poll: float | None = None
        self._raw_cols: list[str] = []

    @property
    def available(self) -> bool:
        return self.error is None

    def poll(self) -> pd.DataFrame:
        empty = pd.DataFrame(columns=self.columns + ["t_s"] if self.columns else ["t_s"])
        try:
            snap = self.reader.read()
        except HWiNFONotAvailable as exc:
            self.error = str(exc)
            self.reader.close()
            return empty
        except Exception as exc:  # never let a sensor hiccup kill the dashboard
            self.error = f"{type(exc).__name__}: {exc}"
            self.reader.close()
            return empty
        self.error = None
        if snap.poll_time == self._last_poll:
            return empty
        self._last_poll = snap.poll_time
        now = time.time()
        if self._t0 is None:
            self._t0 = now
            self._raw_cols = list(snap.columns)
            self.columns = unique_columns(self._raw_cols)
        if list(snap.columns) == self._raw_cols:
            vals = list(snap.values)
        else:  # column set changed: keep the original columns
            by_name = dict(zip(unique_columns(list(snap.columns)), snap.values))
            vals = [by_name.get(n, float("nan")) for n in self.columns]
        row = np.array(vals + [now - self._t0], dtype=float).reshape(1, -1)
        df = pd.DataFrame(row, columns=self.columns + ["t_s"])
        self._add(df)
        return df

    def close(self) -> None:
        self.reader.close()


# ------------------------------------------------------------------ session helpers

def session_status(run_dir: str | Path) -> dict[str, Any] | None:
    """Parsed ``status.json`` of a session run dir, or None."""
    path = Path(run_dir) / "status.json"
    for attempt in range(3):  # a read can collide with the runner's os.replace on Windows
        try:
            data = json.loads(path.read_text("utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except PermissionError:
            time.sleep(0.01 * (attempt + 1))
        except (OSError, ValueError):
            return None
    return None


def _age_s(iso: str | None) -> float | None:
    try:
        return (datetime.now() - datetime.fromisoformat(str(iso))).total_seconds()
    except (TypeError, ValueError):
        return None


def active_session(conn: Any, data_dir: str | Path | None = None,
                   stale_s: float = 120.0) -> dict[str, Any] | None:
    """Latest session with status 'running', or None.

    With ``data_dir`` a session whose runner stopped updating ``status.json`` for ``stale_s``
    seconds (crashed process) is ignored.
    """
    rows = conn.execute("SELECT * FROM sessions WHERE status='running' ORDER BY id DESC").fetchall()
    for sess in rows:
        if data_dir is None:
            return sess
        run_dir = Path(data_dir) / "runs" / str(sess["id"])
        st = session_status(run_dir)
        if st is None:
            # unreadable for a moment (on Windows a read can collide with the runner's atomic
            # replace): judge the runner by the file's modification time instead
            try:
                mtime_age = time.time() - (run_dir / "status.json").stat().st_mtime
            except OSError:
                mtime_age = None
            if mtime_age is not None:
                if mtime_age <= stale_s:
                    return sess
                continue
        age = _age_s(st.get("updated_at")) if st else _age_s(sess.get("started_at"))
        if age is None or age <= stale_s:
            return sess
    return None
