"""The test-suite runner process.

    python -m throttleid.session --session-id N [--tests idle,cinebench,prime95,furmark]
        [--mapping NAME] [--data-dir DIR] [--config PATH] [--simulate CSV] [--time-scale K]
        [--game-variant normal|heavy|double] [--no-await]

Loops at 1 Hz (virtual time): read snapshot -> append CSV -> update DataFrame ->
detect events -> stop rules -> abort check.  The page creates the session row.

After the planned steps the session waits for a choice (DESIGN 3.12): ``game <name>`` commands run a
game test (+ cooldown) and return to waiting, ``finish`` or the awaiting timeout ends the session.
Nothing is recorded while waiting.  ``--no-await`` skips this and ends right after the plan.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import gamedetect, metrics, storage
from .csvlog import HWiNFOCsvWriter
from .hwinfo_sm import DEFAULT_MAPPING, HWiNFONotAvailable, HWiNFOReader, Snapshot, unique_columns
from .loads import Load, LoadError, make_load
from .sim import DEFAULT_SIM_MAPPING, SharedMemorySimulator

LOAD_KINDS = ("cinebench", "prime95", "furmark")
ALL_TESTS = ("idle", "cinebench", "prime95", "furmark")
AWAITING_DEFAULT_S = 1800.0
GAME_MAX_DEFAULT_S = 10800.0
NO_BASELINE_COOLDOWN_S = 60.0
CINEBENCH_GRACE_S = 300.0
RETRY_S = 10.0
log = logging.getLogger("throttleid.session")


class Clock:
    """Virtual 1 Hz clock: each tick sleeps 1/K real seconds and advances virtual time by 1 s."""

    def __init__(self, scale: float) -> None:
        self.k = max(scale, 1e-6)
        self.t0 = time.monotonic()
        self.n = 0
        self.start = datetime.now()

    def tick(self) -> datetime:
        self.n += 1
        delay = self.t0 + self.n / self.k - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -5.0 / self.k:  # badly behind: re-anchor instead of bursting
            self.t0 = time.monotonic() - self.n / self.k
        return self.start + timedelta(seconds=self.n)


@dataclass
class Ctx:
    conn: Any
    session_id: int
    data_dir: Path
    run_dir: Path
    cfg: dict
    mcfg: dict
    ambient_c: float | None
    reader: HWiNFOReader
    clock: Clock
    simulate: bool
    n_total: int
    idle_tctl: float | None = None
    last_progress: dict = field(default_factory=dict)
    sim: Any = None                 # SharedMemorySimulator in simulation mode (game trace switching)
    await_choice: bool = True
    next_index: int = 0             # next test file number (grows with each game test)
    n_games: int = 0
    finish_after_game: bool = False
    last_test_id: int | None = None
    last_test_end_s: float = 0.0


# ---------------------------------------------------------------- helpers

def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(5):  # a reader may briefly hold the target open on Windows
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)


def target_seconds(ctx: Ctx, kind: str) -> float:
    d = ctx.cfg["durations"]
    if kind == "cooldown":
        return float(d["cooldown_max_s"] if ctx.idle_tctl is not None else NO_BASELINE_COOLDOWN_S)
    return float({"idle": d["idle_max_s"], "cinebench": d["cinebench_s"],
                  "prime95": d["prime95_max_s"], "furmark": d["furmark_max_s"],
                  "game": d.get("game_max_s", GAME_MAX_DEFAULT_S)}[kind])


def build_load(ctx: Ctx, kind: str, test_no: int) -> Load:
    target = target_seconds(ctx, kind)
    if ctx.simulate:
        return make_load("dummy", ctx.cfg, duration_s=target / ctx.clock.k)
    return make_load(kind, ctx.cfg, log_path=ctx.run_dir / f"{test_no:02d}_{kind}.out")


def read_snapshot(ctx: Ctx) -> Snapshot:
    """Read one snapshot; on HWiNFONotAvailable retry for RETRY_S real seconds, then raise."""
    deadline = time.monotonic() + RETRY_S
    while True:
        try:
            return ctx.reader.read()
        except HWiNFONotAvailable as exc:
            if time.monotonic() >= deadline:
                raise
            log.warning("HWiNFO unavailable (%s); retrying", exc)
            ctx.reader.close()
            time.sleep(1.0)


class Frame:
    """Growing numeric buffer exposed as a DataFrame (unique column names + t_s)."""

    def __init__(self, names: list[str]) -> None:
        self.names = names + ["t_s"]
        self.buf = np.full((1024, len(self.names)), np.nan)
        self.n = 0

    def append(self, values: list[float], t_s: float) -> None:
        if self.n == len(self.buf):
            self.buf = np.vstack([self.buf, np.full_like(self.buf, np.nan)])
        row = self.buf[self.n]
        row[:-1] = values
        row[-1] = t_s
        self.n += 1

    def df(self) -> pd.DataFrame:
        return pd.DataFrame(self.buf[: self.n], columns=self.names)


class TestRun:
    """One test: CSV writer, in-memory frame, optional load, per-tick stop logic."""

    __test__ = False

    def __init__(self, ctx: Ctx, kind: str, index: int, label: str | None = None) -> None:
        self.ctx, self.kind, self.index, self.label = ctx, kind, index, label
        self.target = target_seconds(ctx, kind)
        self.csv_path = ctx.run_dir / f"{index + 1:02d}_{kind}.csv"
        self.test_id = storage.create_test(ctx.conn, ctx.session_id, kind,
                                           storage.rel_path(self.csv_path, ctx.data_dir), label)
        self.detector: gamedetect.GameDetector | None = (
            gamedetect.GameDetector(ctx.cfg.get("game")) if kind == "game" else None)
        self.end_requested = False
        self.load: Load | None = None
        self.writer: HWiNFOCsvWriter | None = None
        self.frame: Frame | None = None
        self.raw_cols: list[str] = []
        self.names: list[str] = []
        self.state: dict = {"cfg": ctx.mcfg, "kind": kind}
        self.t_start: datetime | None = None
        self.warned_cols = False
        self.status = "done"
        self.reason = ""
        self.score: float | None = None
        self.skip_cooldown = False

    # -- events / status
    def event(self, t_s: float, kind: str, msg: str) -> None:
        storage.add_event(self.ctx.conn, self.test_id, t_s, kind, msg)
        log.info("[%s] t=%.0f %s: %s", self.kind, t_s, kind, msg)

    def publish(self, elapsed: float, phase: str = "running") -> None:
        c = self.ctx
        data = {
            "session_id": c.session_id, "test_id": self.test_id, "kind": self.kind,
            "index": self.index + 1, "total": c.n_total, "elapsed_s": round(elapsed, 1),
            "target_s": self.target, "phase": phase, "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        if self.detector is not None:
            data.update(game_state=self.detector.state, game_name=self.label,
                        segments=[list(sg) for sg in self.detector.segments])
        write_json_atomic(c.run_dir / "status.json", data)

    # -- data
    def _open_writer(self, snap: Snapshot) -> None:
        self.raw_cols = list(snap.columns)
        self.names = unique_columns(self.raw_cols)
        self.writer = HWiNFOCsvWriter(self.csv_path, snap.columns, snap.units, snap.sensor_names)
        self.frame = Frame(self.names)

    def _values(self, snap: Snapshot, t_s: float) -> list[float]:
        if list(snap.columns) == self.raw_cols:
            return list(snap.values)
        if not self.warned_cols:
            self.warned_cols = True
            self.event(t_s, "columns_changed",
                       f"HWiNFO column set changed ({len(self.raw_cols)} -> {len(snap.columns)} readings); "
                       "keeping the original columns")
        by_name = dict(zip(unique_columns(list(snap.columns)), snap.values))
        return [by_name.get(n, float("nan")) for n in self.names]

    def ingest(self, snap: Snapshot, ts: datetime) -> pd.DataFrame:
        if self.writer is None:
            self._open_writer(snap)
            self.t_start = ts
        assert self.writer and self.frame and self.t_start
        t_s = (ts - self.t_start).total_seconds()
        vals = self._values(snap, t_s)
        self.writer.write(ts, vals)
        self.frame.append(vals, t_s)
        return self.frame.df()

    # -- stop logic
    def check_stop(self, df: pd.DataFrame, t_s: float) -> bool:
        """Set self.status/reason and return True when this test should end."""
        c, k = self.ctx, self.kind
        if k == "idle":
            if metrics.idle_settled(df, c.mcfg):
                self.reason = "idle settled"
            elif t_s >= self.target:
                self.reason = f"max duration {self.target:.0f} s reached"
        elif k == "game":
            if self.end_requested:
                self.reason = "finish requested" if c.finish_after_game else "ended by user"
            elif self.detector is not None and self.detector.game_closed(df):
                self.reason = "game closed (GPU idle)"
                self.event(t_s, "game_closed", "GPU idle - game closed, ending the game test")
            elif t_s >= self.target:
                self.reason = f"max duration {self.target:.0f} s reached"
        elif k == "cooldown":
            if metrics.cooled_down(df, c.idle_tctl, c.mcfg):
                self.reason = "cooled down to idle baseline"
            elif t_s >= self.target:
                self.reason = f"max duration {self.target:.0f} s reached"
        elif k == "cinebench":
            if not self.load.is_running():  # type: ignore[union-attr]
                self.reason = "cinebench finished"
            elif t_s >= self.target + CINEBENCH_GRACE_S:
                self.reason, self.status = "safety cap exceeded", "failed"
        else:
            stop, why = metrics.should_stop(df, k, c.mcfg, t_s)
            if stop:
                self.reason = why
            elif not self.load.is_running():  # type: ignore[union-attr]
                self.reason, self.status = "load exited early", "failed"
        return bool(self.reason)

    def game_tick(self, df: pd.DataFrame, t_s: float) -> None:
        """Detector events + page commands (manual marks, end of game) for one tick."""
        det = self.detector
        assert det is not None
        for et, ek, em in det.update(df):
            self.event(et, ek, em)
        while (cmd := storage.pop_command(self.ctx.conn, self.ctx.session_id)) is not None:
            name = cmd["cmd"]
            if name == "mark_start":
                self.event(*det.mark_start(t_s))
            elif name == "mark_end":
                self.event(*det.mark_end(t_s))
            elif name == "end_game":
                self.end_requested = True
            elif name == "finish":
                self.end_requested = True
                self.ctx.finish_after_game = True
            else:
                log.info("command %r ignored during a game test", name)

    # -- finish
    def finish(self, df: pd.DataFrame | None) -> None:
        c = self.ctx
        if self.detector is not None and df is not None and len(df):
            ev = self.detector.finalize(float(df["t_s"].iloc[-1]), manual=self.end_requested)
            if ev is not None:
                self.event(*ev)
        if self.load is not None:
            self.load.stop()
            if self.kind == "cinebench" and self.status == "done":
                self.score = self.load.result().get("score")
            if self.kind == "prime95":
                errs = self.load.result().get("errors") or []
                if errs:
                    self.event(df["t_s"].iloc[-1] if df is not None and len(df) else 0.0,
                               "prime95_error", "; ".join(errs[:3]))
                    self.status = "failed"
                    self.reason = (self.reason + "; " if self.reason else "") + "Prime95 reported errors"
        if self.writer is not None:
            self.writer.close()
        if df is not None and len(df) > 1:
            try:
                m = self.compute_metrics(df)
                if m:
                    storage.set_metrics(c.conn, self.test_id, m)
            except Exception as exc:  # metrics must never lose the run
                log.exception("metrics failed")
                self.event(0.0, "error", f"metrics failed: {exc}")
        storage.finish_test(c.conn, self.test_id, self.status, self.reason or None, self.score)
        c.last_test_id = self.test_id
        c.last_test_end_s = float(df["t_s"].iloc[-1]) if df is not None and len(df) else 0.0

    def game_metrics(self, df: pd.DataFrame) -> dict:
        det = self.detector
        assert det is not None
        segs = det.segments
        if segs:
            mask = gamedetect.benchmark_mask(df, segs)
        else:  # not detected: the whole in-game period (or everything if no game was seen either)
            t = df["t_s"].to_numpy(dtype=float)
            mask = t >= (det.game_start_s if det.game_start_s is not None else -np.inf)
        m = metrics.compute_game_metrics(df, mask, self.ctx.ambient_c)
        m["bench_detected"] = (1.0 if segs else 0.0, "")
        if segs:
            m["bench_start_s"] = (float(segs[0][0]), "s")
            m["bench_end_s"] = (float(segs[0][1] if segs[0][1] is not None else df["t_s"].iloc[-1]), "s")
        return m

    def compute_metrics(self, df: pd.DataFrame) -> dict:
        k, c = self.kind, self.ctx
        if k == "idle":
            m = metrics.compute_idle_metrics(df)
            if "idle_tctl_c" in m:
                c.idle_tctl = m["idle_tctl_c"][0]
            return m
        if k in ("cinebench", "prime95"):
            return metrics.compute_cpu_metrics(df, c.ambient_c)
        if k == "furmark":
            return metrics.compute_gpu_metrics(df)
        if k == "game":
            return self.game_metrics(df)
        return metrics.compute_cooldown_metrics(df, c.idle_tctl)


# ------------------------------------------------------------ main loop

def run_test(ctx: Ctx, kind: str, index: int, label: str | None = None) -> str:
    """Run one test to completion; returns 'done', 'failed', 'aborted' or 'crashed'."""
    run = TestRun(ctx, kind, index, label)
    df: pd.DataFrame | None = None
    crashed = False
    try:
        run.publish(0.0)
        if kind in LOAD_KINDS:
            run.load = build_load(ctx, kind, index + 1)
            run.load.start()
        if kind == "game" and ctx.sim is not None:
            ctx.sim.set_mode("game")  # simulation: replay the synthetic game trace
        while True:
            ts = ctx.clock.tick()
            df = run.ingest(read_snapshot(ctx), ts)
            t_s = float(df["t_s"].iloc[-1])
            if kind in LOAD_KINDS:
                for et, ek, em in metrics.detect_events(df, run.state):
                    run.event(et, ek, em)
            if storage.abort_requested(ctx.conn, ctx.session_id):
                run.status, run.reason = "aborted", "aborted by user"
                break
            if kind == "game":
                run.game_tick(df, t_s)
            if run.check_stop(df, t_s):
                break
            run.publish(t_s)
        run.publish(float(df["t_s"].iloc[-1]), "stopping")
    except LoadError as exc:
        run.status, run.reason = "failed", f"load error: {exc}"
        run.event(0.0, "error", str(exc))
        run.skip_cooldown = True
    except KeyboardInterrupt:
        run.status, run.reason = "aborted", "interrupted"
    except Exception as exc:
        log.exception("test %s crashed", kind)
        crashed = True
        run.status, run.reason = "failed", f"error: {exc}"
        run.event(float(df["t_s"].iloc[-1]) if df is not None and len(df) else 0.0, "error",
                  f"{type(exc).__name__}: {exc}")
    finally:
        try:
            run.finish(df)
        except Exception:
            log.exception("finish failed")
        if kind == "game" and ctx.sim is not None:
            ctx.sim.set_mode("base")
    ctx.last_progress = {"skip_cooldown": run.skip_cooldown}
    return "crashed" if crashed else run.status


def plan(tests: list[str]) -> list[str]:
    """Selected tests in canonical order with a cooldown after each load test."""
    out: list[str] = []
    for kind in ALL_TESTS:
        if kind in tests:
            out.append(kind)
            if kind in LOAD_KINDS:
                out.append("cooldown")
    return out


def write_awaiting(ctx: Ctx, since: datetime, elapsed: float, timeout: float) -> None:
    write_json_atomic(ctx.run_dir / "status.json", {
        "session_id": ctx.session_id, "test_id": None, "kind": "awaiting", "index": ctx.next_index,
        "total": ctx.n_total, "elapsed_s": round(elapsed, 1), "target_s": timeout,
        "phase": "awaiting_choice", "awaiting_since": since.isoformat(timespec="seconds"),
        "awaiting_timeout_s": timeout, "games_done": ctx.n_games,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })


def run_game(ctx: Ctx, label: str | None) -> str:
    """One game test followed by its cooldown; returns 'aborted'/'crashed' or 'done'."""
    ctx.n_games += 1
    label = (label or "").strip() or f"Game {ctx.n_games}"
    idx = ctx.next_index
    ctx.n_total = max(ctx.n_total, idx + 2)
    ctx.next_index += 2
    outcome = run_test(ctx, "game", idx, label)
    if outcome in ("aborted", "crashed"):
        return outcome
    outcome = run_test(ctx, "cooldown", idx + 1)
    return outcome if outcome in ("aborted", "crashed") else "done"


def await_choice(ctx: Ctx) -> str:
    """Wait for ``game`` / ``finish`` commands (nothing recorded). Returns the session status."""
    timeout = float(ctx.cfg["durations"].get("awaiting_timeout_s", AWAITING_DEFAULT_S))
    since, waited = datetime.now(), 0.0
    log.info("awaiting choice (timeout %.0f s)", timeout)
    while True:
        write_awaiting(ctx, since, waited, timeout)
        ctx.clock.tick()
        waited += 1.0
        if storage.abort_requested(ctx.conn, ctx.session_id):
            return "aborted"
        cmd = storage.pop_command(ctx.conn, ctx.session_id)
        if cmd is not None:
            if cmd["cmd"] == "finish":
                log.info("finish requested")
                return "done"
            if cmd["cmd"] == "game":
                outcome = run_game(ctx, cmd.get("arg"))
                if outcome == "aborted":
                    return "aborted"
                if outcome == "crashed":
                    return "failed"
                if ctx.finish_after_game:
                    return "done"
                since, waited = datetime.now(), 0.0
                continue
            log.info("command %r ignored while awaiting a choice", cmd["cmd"])
        if waited >= timeout:
            msg = f"No choice for {timeout:.0f} s - session finished automatically"
            log.info(msg)
            if ctx.last_test_id is not None:
                storage.add_event(ctx.conn, ctx.last_test_id, ctx.last_test_end_s, "awaiting_timeout", msg)
            return "done"


def run_session(ctx: Ctx, steps: list[str]) -> str:
    """Execute the plan, then (unless disabled) wait for game / finish choices; returns the session status."""
    status = _run_steps(ctx, steps)
    ctx.next_index = len(steps)
    if status != "done" or not ctx.await_choice:
        return status
    return await_choice(ctx)


def _run_steps(ctx: Ctx, steps: list[str]) -> str:
    for i, kind in enumerate(steps):
        outcome = run_test(ctx, kind, i)
        if outcome == "aborted":
            return "aborted"
        if outcome == "crashed":
            return "failed"
        if outcome == "failed" and ctx.last_progress.get("skip_cooldown") and i + 1 < len(steps) \
                and steps[i + 1] == "cooldown":
            steps.pop(i + 1)
            ctx.n_total = len(steps)
    return "done"


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=run_dir / "session.log", level=logging.INFO, force=True,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")


def sim_game_variants() -> list[str]:
    from .sim import GAME_VARIANTS
    return list(GAME_VARIANTS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ThrottleID live test session runner")
    ap.add_argument("--session-id", type=int, required=True)
    ap.add_argument("--tests", default=",".join(ALL_TESTS))
    ap.add_argument("--mapping", default=None, help="shared-memory mapping name")
    ap.add_argument("--data-dir", default=str(storage.DATA_DIR))
    ap.add_argument("--config", default=None)
    ap.add_argument("--simulate", default=None, help="sample HWiNFO CSV to replay; loads become dummies")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--game-variant", default="normal", choices=sim_game_variants(),
                    help="simulation: synthetic game trace used by game tests")
    ap.add_argument("--no-await", action="store_true",
                    help="end the session right after the planned steps (no game/finish choice)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    data_dir = Path(a.data_dir)
    run_dir = data_dir / "runs" / str(a.session_id)
    setup_logging(run_dir)
    conn = storage.connect(data_dir / "throttleid.db")
    cfg = cfgmod.load_config(a.config)
    tests = [t.strip() for t in a.tests.split(",") if t.strip() in ALL_TESTS]
    steps = plan(tests)
    sess = storage.get_session(conn, a.session_id) or {}
    sim: SharedMemorySimulator | None = None
    status = "failed"
    ctx: Ctx | None = None
    try:
        if a.simulate:
            sim = SharedMemorySimulator(a.simulate, DEFAULT_SIM_MAPPING, speed=a.time_scale,
                                        game=a.game_variant)
            sim.start(loop=True)
            mapping = DEFAULT_SIM_MAPPING
        else:
            mapping = a.mapping or DEFAULT_MAPPING
        reader = HWiNFOReader(mapping, rtss=not a.simulate)  # the simulator must not mix in real RTSS FPS
        ctx = Ctx(conn, a.session_id, data_dir, run_dir, cfg, cfgmod.metrics_cfg(cfg),
                  sess.get("ambient_c"), reader, Clock(a.time_scale), bool(a.simulate), len(steps))
        ctx.sim, ctx.await_choice = sim, not a.no_await
        log.info("session %s start: %s (scale %s, simulate=%s)", a.session_id, steps, a.time_scale, a.simulate)
        status = run_session(ctx, steps)
    except KeyboardInterrupt:
        status = "aborted"
    except Exception:
        log.exception("session failed")
        status = "failed"
    finally:
        if sim is not None:
            sim.close()
        if ctx is not None:
            ctx.reader.close()
        storage.finish_session(conn, a.session_id, status)
        log.info("session %s finished: %s", a.session_id, status)
        try:
            st = run_dir / "status.json"
            data = json.loads(st.read_text("utf-8")) if st.exists() else {}
            data.update(phase=status, updated_at=datetime.now().isoformat(timespec="seconds"))
            write_json_atomic(st, data)
        except Exception:
            pass
    return 0 if status in ("done", "aborted") else 1


if __name__ == "__main__":
    sys.exit(main())
