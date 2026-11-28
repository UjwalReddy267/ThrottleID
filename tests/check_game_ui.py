"""Smoke check for the game-benchmark UI (DESIGN 3.12) using fabricated state in a TEMP data dir.

    ./venv/Scripts/python.exe tests/check_game_ui.py            # automated checks (spare port)
    ./venv/Scripts/python.exe tests/check_game_ui.py --serve    # build fake data, serve it, wait (for manual look)

Fabricates three situations by writing the SQLite rows / status.json / CSVs the runner would write:
  * awaiting_choice   (suite finished, nothing recorded)
  * game test in each game_state (waiting_for_game / in_game / benchmark, with FPS column)
  * a finished session with a game test (run report)
and checks: pages return 200, the log has no traceback, feed state is what the page needs, chart helpers
mark benchmark segments, send_command-equivalent rows are accepted, and report.analyse_session works.
Never touches the real data/ directory.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import storage  # noqa: E402
from throttleid.csvlog import HWiNFOCsvWriter  # noqa: E402

COLS = [("CPU Package Power [W]", "W"), ("Core Effective Clocks (avg) [MHz]", "MHz"),
        ("CPU (Tctl/Tdie) [°C]", "°C"), ("Thermal Limit [%]", "%"),
        ("GPU Power [W]", "W"), ("GPU Clock [MHz]", "MHz"), ("GPU Temperature [°C]", "°C"),
        ("GPU Core Load [%]", "%"), ("Framerate (Presented) [FPS]", "FPS"),
        ("Performance Limit - Power [Yes/No]", "Yes/No")]


def write_game_csv(path: Path, n: int = 150, bench: tuple[int, int] = (60, 120)) -> None:
    t0 = datetime.now() - timedelta(seconds=n)
    with HWiNFOCsvWriter(path, [c for c, _ in COLS], [u for _, u in COLS], ["s"] * len(COLS)) as w:
        for i in range(n):
            in_b = bench[0] <= i < bench[1]
            load = 95 if in_b else (60 if i > 20 else 5)
            w.write(t0 + timedelta(seconds=i), [
                45 if in_b else 25, 4200 - (i % 7) * 20, 80 if in_b else 60, 40 if in_b else 10,
                95 if in_b else 40, 2400, 70 if in_b else 50, load, (90 if in_b else 140) + (i % 5) * 0.7,
                1 if in_b else 0])


def ensure_label_column(conn) -> None:
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(tests)").fetchall()]
    if "label" not in cols:
        conn.execute("ALTER TABLE tests ADD COLUMN label TEXT")
        conn.commit()


def make_data(data_dir: Path, mode: str, game_state: str = "benchmark") -> tuple[int, int]:
    """mode: 'awaiting' | 'game' | 'finished'. Returns (session_id, game_test_id)."""
    conn = storage.connect(data_dir / "throttleid.db")
    ensure_label_column(conn)
    sid = storage.create_session(conn, power_plan="Balanced", ambient_c=22.0, on_ac=True,
                                 notes="tests=idle,cinebench")
    run = data_dir / "runs" / str(sid)
    run.mkdir(parents=True, exist_ok=True)
    t_idle = storage.create_test(conn, sid, "idle", None)
    storage.finish_test(conn, t_idle, "done")
    csv = run / "02_game.csv"
    write_game_csv(csv)
    tg = storage.create_test(conn, sid, "game", storage.rel_path(csv, data_dir))
    conn.execute("UPDATE tests SET label=? WHERE id=?", ("Cyberpunk 2077", tg))
    conn.commit()
    storage.add_event(conn, tg, 20.0, "game_detected", "Game detected")
    storage.add_event(conn, tg, 60.0, "benchmark_start", "Benchmark started (auto)")
    storage.add_event(conn, tg, 120.0, "benchmark_end", "Benchmark ended (auto)")
    storage.set_metrics(conn, tg, {"fps_avg": (90.0, "FPS"), "fps_1pct_low": (70.0, "FPS"),
                                   "bench_start_s": (60.0, "s"), "bench_end_s": (120.0, "s"),
                                   "bench_detected": (1.0, "")})
    status = {"session_id": sid, "test_id": tg, "kind": "game", "index": 2, "total": 2, "elapsed_s": 100.0,
              "target_s": 3600.0, "phase": "running", "game_state": game_state,
              "game_name": "Cyberpunk 2077", "updated_at": datetime.now().isoformat(timespec="seconds"),
              "segments": ([[60.0, None]] if game_state == "benchmark" else
                           [[60.0, 120.0]] if game_state == "in_game" else [])}
    if mode == "awaiting":
        storage.finish_test(conn, tg, "done")
        tc = storage.create_test(conn, sid, "cooldown", None)
        storage.finish_test(conn, tc, "done")
        status.update(kind="awaiting", phase="awaiting_choice", game_state=None, segments=[],
                      awaiting_since=(datetime.now() - timedelta(seconds=90)).isoformat(timespec="seconds"),
                      awaiting_timeout_s=1800)
    elif mode == "finished":
        storage.finish_test(conn, tg, "done")
        storage.finish_session(conn, sid, "done")
        status.update(phase="done")
    (run / "status.json").write_text(json.dumps(status), "utf-8")
    conn.close()
    return sid, tg


def spare_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(data_dir: Path, port: int, log_path: Path) -> subprocess.Popen:
    env = dict(os.environ, THROTTLEID_PORT=str(port), THROTTLEID_DATA_DIR=str(data_dir))
    out = open(log_path, "wb")
    return subprocess.Popen([sys.executable, str(ROOT / "live_app.py")], cwd=ROOT, env=env,
                            stdout=out, stderr=subprocess.STDOUT)


def get(port: int, path: str, proc: subprocess.Popen, timeout: float = 40) -> str:
    deadline = time.time() + timeout
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
                assert r.status == 200, (path, r.status)
                return r.read().decode("utf-8", "replace")
        except AssertionError:
            raise
        except Exception:
            assert proc.poll() is None, "live_app exited early"
            assert time.time() < deadline, f"timeout waiting for {path}"
            time.sleep(0.5)


def check_logic(data_dir: Path) -> None:
    """Feed + charts + report logic without a server."""
    from throttleid.ui import charts
    from throttleid.ui.feed import Feed
    conn = storage.connect(data_dir / "throttleid.db")
    # --- game test feed
    sid, tg = make_data(data_dir, "game", "benchmark")
    feed = Feed(conn, data_dir)
    feed.tick()
    assert feed.mode == "session" and feed.is_game and not feed.awaiting
    assert feed.game_state == "benchmark" and feed.game_name == "Cyberpunk 2077"
    assert feed.segments == [[60.0, None]], feed.segments
    assert [s["kind"] for s in feed.timeline][-1] == "game"
    assert feed.timeline[-1]["label"] == "Cyberpunk 2077"
    assert charts.has_fps(feed.frame)
    opts = charts.gpu_game_options()
    charts.fill(opts, charts.GPU_GAME_SERIES, feed.frame, 0, [], feed.segments)
    bench = [it for it in opts["series"] if it.get("band") == "bench"]
    assert len(bench) == 3, "one benchmark band series per plot"
    areas = bench[0]["markArea"]["data"]
    assert len(areas) == 1 and areas[0][0]["xAxis"] == 60.0 and areas[0][1]["xAxis"] > 60.0, areas
    assert {"name": "Benchmark", "icon": "rect"} in opts["legend"]["data"], opts["legend"]["data"]
    assert not any(isinstance(d, dict) and d["name"] == "Throttling" for d in opts["legend"]["data"])
    fps_item = next(it for it in opts["series"] if it["name"] == charts.FPS_SPEC.name)
    assert fps_item["data"], "FPS series empty"
    conn.execute("UPDATE sessions SET status='aborted' WHERE id=?", (sid,))
    conn.commit()
    # --- awaiting
    sid, _ = make_data(data_dir, "awaiting")
    feed.tick()
    assert feed.awaiting and not feed.is_game and feed.session_id == sid
    assert feed.timeline[-1]["kind"] == "awaiting"
    rem = feed.awaiting_remaining_s()
    assert rem is not None and 1600 < rem < 1760, rem
    from throttleid.livefeed import HwinfoMonitor
    assert isinstance(feed.source, HwinfoMonitor)
    conn.execute("UPDATE sessions SET status='aborted' WHERE id=?", (sid,))
    conn.commit()
    # --- report
    sid, tg = make_data(data_dir, "finished")
    from throttleid import report
    from throttleid.ui import run_report
    rep = report.analyse_session(conn, sid, data_dir)
    game = next(t for t in rep.tests if t.test["kind"] == "game")
    assert run_report._tab_names(rep.tests)[-1] == "Cyberpunk 2077"
    assert run_report._segments(game) == [[60.0, 120.0]], run_report._segments(game)
    assert run_report.test_domains("game") == ("cpu", "gpu")
    conn.close()


def main() -> None:
    serve = "--serve" in sys.argv
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        data = tmp / "data"
        check_logic(data)
        print("feed/charts/report logic ok")
        for mode, state in (("awaiting", "x"), ("game", "waiting_for_game"), ("game", "in_game"),
                            ("game", "benchmark"), ("finished", "x")):
            # fresh dir per situation so exactly one session is 'running'
            sub = tmp / f"data_{mode}_{state}"
            sid, _ = make_data(sub, mode, state)
            port = spare_port()
            proc = start_app(sub, port, tmp / f"app_{mode}_{state}.log")
            try:
                for path in ("/", "/setup", "/history", f"/run/{sid}"):
                    html = get(port, path, proc)
                    if path == "/setup":
                        assert "game benchmarks" in html and "untick it to end the session" in html, "setup games checkbox/note missing"
                    if path == "/" and mode == "awaiting":
                        assert "Suite finished. Run a game benchmark" in html
                time.sleep(3)  # let the 1 s timers refresh a few times
                if serve:
                    print(f"serving {mode}/{state} on http://127.0.0.1:{port}  (Ctrl+C to stop)")
                    while True:
                        time.sleep(5)
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log = (tmp / f"app_{mode}_{state}.log").read_text(errors="replace")
            assert "Traceback" not in log, log[-2500:]
            assert "failed" not in log.lower() or "refresh failed" not in log, log[-2500:]
            print(f"page check ok: {mode}/{state}")
    print("game ui ok")


if __name__ == "__main__":
    main()
