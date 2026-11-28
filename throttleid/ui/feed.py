"""Shared live state for the dashboard: picks the data source, alerts, metrics, events.

One ``Feed`` serves all browser clients; ``tick()`` runs once per second on the event loop,
so clients read it without locking.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from throttleid import metrics, storage
from throttleid.metrics import Alert, domain_state, throttle_status
from throttleid.livefeed import CsvTail, HwinfoMonitor, active_session, session_status
from throttleid.session import LOAD_KINDS, plan

log = logging.getLogger("throttleid.live")

METRICS_EVERY_S = 5.0
LOG_MAX = 300


class Feed:
    def __init__(self, conn: Any, data_dir: Path) -> None:
        self.conn, self.data_dir = conn, Path(data_dir)
        self.source: CsvTail | HwinfoMonitor | None = None
        self.mode = "unavailable"  # session | monitor | unavailable
        self.epoch = 0  # bumped whenever the displayed data source changes (charts reset)
        self.version = 0  # bumped whenever there is new data to draw
        # session context
        self.session: dict | None = None
        self.session_id: int | None = None
        self.test_id: int | None = None
        self.status: dict | None = None
        self.tests: list[dict] = []
        self.timeline: list[dict] = []
        self.events: list[dict] = []
        # game / awaiting-choice state (from status.json)
        self.awaiting = False
        self.awaiting_since: str | None = None
        self.awaiting_timeout_s: float | None = None
        self.game_state: str | None = None  # waiting_for_game | in_game | benchmark
        self.game_name: str | None = None
        self.segments: list[list] = []  # [[start_s, end_s | None], ...]
        self._src_key: tuple | None = None
        self.finished: dict | None = None  # {seq, id, status}
        self._finished_seq = 0
        # analysis
        self.alerts: list[Alert] = []
        self.states = {"cpu": "ok", "gpu": "ok"}
        self.intervals: dict[str, list[list[float]]] = {"cpu": [], "gpu": []}
        self.alert_log: list[dict] = []
        self.cpu_metrics: dict = {}
        self.gpu_metrics: dict = {}
        self._active_keys: set[tuple] = set()
        self._last_metrics = 0.0
        self.error: str | None = None
        self.ticks = 0

    # ---------------------------------------------------------------- properties
    @property
    def frame(self) -> pd.DataFrame:
        return self.source.frame if self.source is not None else pd.DataFrame(columns=["t_s"])

    @property
    def dropped(self) -> int:
        return self.source.dropped if self.source is not None else 0

    @property
    def test(self) -> dict | None:
        return next((t for t in self.tests if t["id"] == self.test_id), None)

    @property
    def is_game(self) -> bool:
        """A game test is the current step (and the session is not waiting for a choice)."""
        t = self.test
        return bool(self.mode == "session" and not self.awaiting and t and t["kind"] == "game")

    def awaiting_remaining_s(self) -> float | None:
        if not self.awaiting or not self.awaiting_since or not self.awaiting_timeout_s:
            return None
        try:
            since = datetime.fromisoformat(str(self.awaiting_since))
        except ValueError:
            return None
        return max(0.0, float(self.awaiting_timeout_s) - (datetime.now() - since).total_seconds())

    # ---------------------------------------------------------------- tick
    def tick(self) -> None:
        try:
            self._tick()
        except Exception:  # the dashboard must survive any single bad tick
            log.exception("feed tick failed")
            self.error = "internal error, see server log"

    def _tick(self) -> None:
        self.ticks += 1
        self.error = None
        sess = active_session(self.conn, self.data_dir)
        if sess is not None:
            self._session_tick(sess)
        else:
            if self.session_id is not None:
                self._end_session()
            self._monitor_tick()
        new = self.source.poll() if self.source is not None else pd.DataFrame()
        if self.mode != "session":
            self.mode = "monitor" if self.source.available else "unavailable"  # type: ignore[union-attr]
        if len(new):
            self.version += 1
        self._analyse(new)

    # ---------------------------------------------------------------- sources
    def _reset(self, source: CsvTail | HwinfoMonitor | None) -> None:
        if isinstance(self.source, HwinfoMonitor):
            self.source.close()
        self.source = source
        self.epoch += 1
        self.version += 1
        self.alerts, self.states = [], {"cpu": "ok", "gpu": "ok"}
        self.intervals = {"cpu": [], "gpu": []}
        self.cpu_metrics, self.gpu_metrics = {}, {}
        self._active_keys = set()
        self._last_metrics = 0.0

    def _session_tick(self, sess: dict) -> None:
        sid = sess["id"]
        if sid != self.session_id:
            self.session_id, self.test_id, self._src_key = sid, None, None
            self._reset(None)
        self.mode = "session"
        self.session = sess
        run_dir = self.data_dir / "runs" / str(sid)
        self.status = session_status(run_dir)
        st = self.status or {}
        self.awaiting = st.get("phase") == "awaiting_choice"
        self.awaiting_since = st.get("awaiting_since") if self.awaiting else None
        self.awaiting_timeout_s = st.get("awaiting_timeout_s") if self.awaiting else None
        self.tests = storage.get_tests(self.conn, sid)
        self.timeline = self._build_timeline(sess)
        cur = self.tests[-1] if self.tests else None
        # game info is only meaningful while a game test is the current step
        in_game_test = bool(cur and cur["kind"] == "game" and not self.awaiting)
        segs = [[float(a), None if b is None else float(b)] for a, b in (st.get("segments") or [])]             if in_game_test else []
        game_state = st.get("game_state") if in_game_test else None
        game_name = (st.get("game_name") or cur.get("label")) if in_game_test else None
        if (segs, game_state) != (self.segments, self.game_state):
            self.version += 1  # redraw benchmark shading
        self.segments, self.game_state, self.game_name = segs, game_state, game_name
        if self.awaiting:
            # nothing is recorded while awaiting a choice: show live Monitor-style data, keep the header
            if self._src_key != (sid, "awaiting"):
                self._src_key, self.test_id = (sid, "awaiting"), cur["id"] if cur else None
                self._reset(HwinfoMonitor())
            self.events = storage.get_events(self.conn, cur["id"]) if cur else []
        elif cur:
            if self._src_key != (sid, cur["id"]):
                self._src_key, self.test_id = (sid, cur["id"]), cur["id"]
                path = storage.abs_path(cur["csv_path"], self.data_dir) if cur["csv_path"] else None
                self._reset(CsvTail(path) if path else None)
            self.events = storage.get_events(self.conn, cur["id"])
        else:
            self.events = []

    def _end_session(self) -> None:
        final = storage.get_session(self.conn, self.session_id) or {}
        self._finished_seq += 1
        self.finished = {"seq": self._finished_seq, "id": self.session_id,
                         "status": final.get("status", "done")}
        self.session = self.session_id = self.test_id = self.status = self._src_key = None
        self.awaiting, self.awaiting_since, self.awaiting_timeout_s = False, None, None
        self.game_state = self.game_name = None
        self.segments = []
        self.mode = "monitor"
        self.tests, self.timeline, self.events = [], [], []
        self._reset(None)

    def _monitor_tick(self) -> None:
        if not isinstance(self.source, HwinfoMonitor):
            self._reset(HwinfoMonitor())
            self.alert_log = []

    def _build_timeline(self, sess: dict) -> list[dict]:
        notes = str(sess.get("notes") or "")
        planned: list[str] = []
        if notes.startswith("tests="):
            planned = plan([t for t in notes[6:].split(",") if t])
        steps = [{"kind": t["kind"], "status": t["status"], "reason": t.get("stop_reason"),
                  "label": t.get("label")} for t in self.tests]
        steps += [{"kind": k, "status": "pending", "reason": None, "label": None}
                  for k in planned[len(self.tests):]]
        total = int((self.status or {}).get("total") or 0)
        keep = max(total, len(self.tests))
        if total and len(steps) > keep:
            steps = steps[:keep]
        if (self.status or {}).get("phase") == "awaiting_choice":
            steps.append({"kind": "awaiting", "status": "running", "reason": None, "label": None})
        return steps

    # ---------------------------------------------------------------- analysis
    def _analyse(self, new: pd.DataFrame) -> None:
        df = self.frame
        if len(df) < 2:
            return
        t = df["t_s"].to_numpy()
        t_last = float(t[-1])
        try:
            # Full frame: throttle_status judges the last 5 s itself and traces episode starts back
            # up to 1 h, so a pre-sliced tail would cap the reported "for N s" duration.
            self.alerts = list(throttle_status(df))
        except Exception:
            log.exception("throttle_status failed")
            self.alerts = []
        for dom in ("cpu", "gpu"):
            self.states[dom] = domain_state(self.alerts, dom)
            self._track_interval(dom, t_last, float(new["t_s"].iloc[0]) if len(new) else t_last)
        self._log_transitions(t_last)
        now = time.monotonic()
        if now - self._last_metrics >= METRICS_EVERY_S:
            self._last_metrics = now
            self._compute_metrics(df)

    def _track_interval(self, dom: str, t_last: float, t_new: float) -> None:
        ivs = self.intervals[dom]  # [start_s, end_s, open?]
        is_open = bool(ivs and ivs[-1][2])
        if self.states[dom] == "throttle":
            if is_open:
                ivs[-1][1] = t_last
            else:
                ivs.append([t_new, t_last, True])
            self.version += 1
        elif is_open:
            ivs[-1][2] = False

    def _log_transitions(self, t_last: float) -> None:
        keys = {(a.domain, a.kind, a.level): a for a in self.alerts}
        for k in keys.keys() - self._active_keys:
            self.alert_log.append({"t_s": round(t_last, 1), "kind": f"{k[0]}_{k[2]}_start",
                                   "message": keys[k].title})
        titles = getattr(self, "_active_titles", {})
        for k in self._active_keys - keys.keys():
            self.alert_log.append({"t_s": round(t_last, 1), "kind": f"{k[0]}_{k[2]}_end",
                                   "message": f"{titles.get(k, k[1])} ended"})
        self._active_keys = set(keys)
        self._active_titles = {k: a.title for k, a in keys.items()}
        del self.alert_log[:-LOG_MAX]

    def _compute_metrics(self, df: pd.DataFrame) -> None:
        kind = self.test["kind"] if self.test else None
        ambient = (self.session or {}).get("ambient_c")
        live = self.mode != "session" or self.awaiting
        want_cpu = kind in ("cinebench", "prime95", "game") or live
        want_gpu = kind in ("furmark", "game") or live
        try:
            self.cpu_metrics = metrics.compute_cpu_metrics(df, ambient) if want_cpu else {}
        except Exception:
            log.exception("cpu metrics failed")
        try:
            self.gpu_metrics = metrics.compute_gpu_metrics(df) if want_gpu else {}
        except Exception:
            log.exception("gpu metrics failed")

    # ---------------------------------------------------------------- view helpers
    def display_events(self) -> list[dict]:
        if self.mode == "session":
            return [{"t_s": e["t_s"], "kind": e["kind"], "message": e["message"]} for e in self.events]
        return list(self.alert_log)

    @property
    def is_load_test(self) -> bool:
        t = self.test
        return bool(t and t["kind"] in LOAD_KINDS)
