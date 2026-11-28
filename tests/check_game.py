"""Checks for game-benchmark detection, game metrics, storage commands, the report and the
end-to-end simulated session (awaiting choice -> game -> finish).
Run: venv/Scripts/python.exe tests/check_game.py   (~1 min)
"""
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import config, csvlog, gamedetect as G, metrics as M, report as R, sim, storage  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SAMPLE = ROOT / "files" / "cinebench_30_min.CSV"
SCALE = 20
TOL = 5.0


# ---- helpers ------------------------------------------------------------------------------------
def frame(variant: str = "normal", rate: float = 2.0, seed: int = 0, mutate=None) -> pd.DataFrame:
    """Synthetic trace as a frame with t_s; rate 1.0 repeats every 2 s row (session-style 1 Hz)."""
    tr = sim.make_game_trace(SAMPLE, variant, seed)
    if mutate:
        mutate(tr)
    if rate == 1.0:
        tr = tr.loc[tr.index.repeat(2)].reset_index(drop=True)
    tr["t_s"] = np.arange(len(tr)) * rate
    return tr


def feed_incremental(df: pd.DataFrame, step: int = 1):
    det = G.GameDetector()
    events = []
    for k in range(step, len(df) + step, step):
        events += det.update(df.iloc[:min(k, len(df))])
    return det, events


def close_to(segs, truth, tol=TOL) -> bool:
    return len(segs) == len(truth) and all(
        s[1] is not None and abs(s[0] - a) <= tol and abs(s[1] - b) <= tol for s, (a, b) in zip(segs, truth))


# ---- detection ----------------------------------------------------------------------------------
def check_detector() -> dict:
    stats = {}
    worst = 0.0
    for variant in ("normal", "heavy", "double"):
        truth = sim.game_truth(variant)
        for rate in (2.0, 1.0):
            for seed in range(5):
                df = frame(variant, rate, seed)
                segs = G.detect_segments(df)
                assert close_to(segs, truth), (variant, rate, seed, segs, truth)
                for s, (a, b) in zip(segs, truth):
                    worst = max(worst, abs(s[0] - a), abs(s[1] - b))
        # incremental feeding (what the session does) gives the same segments and the events in order
        df = frame(variant, 1.0, 0)
        det, ev = feed_incremental(df, step=1)
        assert close_to(det.segments, truth), (variant, det.segments)
        kinds = [e[1] for e in ev]
        assert kinds[0] == "game_detected", kinds
        assert kinds.count("benchmark_start") == len(truth) == kinds.count("benchmark_end"), kinds
        assert all("(auto)" in e[2] for e in ev if e[1].startswith("benchmark_")), ev
        assert det.state == "in_game"
        full = G.detect_segments(df)
        assert full == det.segments, (full, det.segments)
        stats[variant] = det.segments
    print(f"  detector ok (worst boundary error {worst:.1f} s over 30 traces); segments: {stats}")

    # menu must never be flagged: nothing before the first truth start, and no segment in the idle tail
    df = frame("normal", 1.0, 3)
    s = G.detect_segments(df)
    assert len(s) == 1 and s[0][0] > 60 and s[0][1] < 215, s
    # heavy menu: the power trigger alone must NOT fire (menu power >= benchmark power)
    heavy = frame("heavy", 1.0, 1)
    nofps = heavy.drop(columns=[c for c in heavy.columns if "FPS" in c or "Frame" in c or "Busy" in c])
    assert G.detect_segments(nofps) == [], "heavy menu without FPS data can't be told apart from the benchmark"
    # a plain menu-only game never triggers
    menu_only = frame("normal", 1.0, 2).iloc[:80].copy()
    assert G.detect_segments(menu_only) == []
    # waiting state without any game load
    idle = frame("normal", 1.0).iloc[:18]
    d = G.GameDetector()
    assert d.update(idle) == [] and d.state == "waiting_for_game"
    print("  menu not flagged / heavy needs FPS / waiting ok")
    return {"worst_err_s": worst}


def check_manual_and_closed() -> None:
    # --- a benchmark with no change in load or FPS: only manual marks can find it
    def flat(tr):
        sel = (np.arange(len(tr)) * 2.0 >= 84) & (np.arange(len(tr)) * 2.0 < 204)
        menu = tr.iloc[35]
        for c in (M.GPU_POWER, M.CPU_POWER, M.GPU_LOAD, M.PM_FPS_COLS[0], M.PM_FRAME_TIME_COLS[0]):
            tr.loc[sel, c] = menu[c] + np.random.default_rng(0).normal(0, 1.0, int(sel.sum()))

    df = frame("normal", 1.0, 0, mutate=flat)
    assert G.detect_segments(df) == [], "flat benchmark must be undetectable"
    det = G.GameDetector()
    t_ev = []
    t_ev += det.update(df.iloc[:100])
    assert det.state == "in_game"
    e = det.mark_start(90.0)
    assert e[1] == "benchmark_start" and "(manual)" in e[2] and det.state == "benchmark", e
    assert det.mark_start(95.0)[1] == "info"      # already running -> ignored
    t_ev += det.update(df.iloc[:210])
    assert det.state == "benchmark" and det.segments == [[90.0, None]], det.segments  # no auto end while menu-like
    e = det.mark_end(200.0)
    assert e[1] == "benchmark_end" and "(manual)" in e[2], e
    assert det.segments == [[90.0, 200.0]] and det.seg_manual == [True] and det.state == "in_game"
    assert det.mark_end(210.0)[1] == "info"       # nothing to end
    mask = G.benchmark_mask(df, det.segments)
    assert mask.sum() == 110 and mask[90] and not mask[89] and not mask[200]
    # open segment runs to the end
    assert G.benchmark_mask(df, [[300.0, None]]).sum() == len(df) - 300
    # a manual start with no mark_end ends when the GPU goes idle (load rule), back-dated
    det2 = G.GameDetector()
    det2.update(df.iloc[:100])
    det2.mark_start(90.0)
    ev = det2.update(df)
    assert det2.segments[0][1] is not None and 230 <= det2.segments[0][1] <= 245, det2.segments
    assert any(k == "benchmark_end" for _, k, _ in ev)
    # finalize closes an open segment
    det3 = G.GameDetector()
    det3.update(df.iloc[:100])
    det3.mark_start(90.0)
    f = det3.finalize(120.0, manual=True)
    assert f and f[1] == "benchmark_end" and det3.segments == [[90.0, 120.0]]
    assert G.GameDetector().finalize(5.0) is None
    # manual start while still waiting for the game
    det4 = G.GameDetector()
    det4.mark_start(3.0)
    assert det4.state == "benchmark" and det4.game_start_s == 3.0

    # --- game_closed
    df = frame("normal", 1.0, 0)
    det = G.GameDetector()
    assert det.game_closed(df) is False            # waiting state
    det.update(df)
    n = len(df)                                    # trace: bench ends at 204, idle from 234 to 314
    assert not det.game_closed(df.iloc[:260])      # only 26 s idle
    assert not det.game_closed(df.iloc[:285])      # 51 s
    assert det.game_closed(df.iloc[:300])          # 66 s of GPU load < 15%  -> closed
    assert det.game_closed(df)
    # no benchmark found: needs 120 s of idle instead of 60
    d2 = G.GameDetector()
    short = df.iloc[:100].copy()
    d2.update(short)
    assert d2.state == "in_game" and not d2.segments
    idle_tail = short.copy()
    idle_tail[M.GPU_LOAD] = np.where(idle_tail["t_s"] > 60, 3.0, idle_tail[M.GPU_LOAD])
    assert not d2.game_closed(idle_tail.iloc[:100])      # 40 s idle
    long_idle = pd.concat([short, short.assign(t_s=short["t_s"] + 100.0)], ignore_index=True)
    long_idle.loc[long_idle["t_s"] > 60, M.GPU_LOAD] = 3.0
    assert d2.game_closed(long_idle)                      # >120 s idle, no benchmark
    print("  manual marks, finalize, benchmark_mask, game_closed ok")


# ---- metrics ------------------------------------------------------------------------------------
def check_metrics() -> None:
    df = frame("normal", 1.0, 0)
    segs = G.detect_segments(df)
    mask = G.benchmark_mask(df, segs)
    m = M.compute_game_metrics(df, mask)
    v = {k: x[0] for k, x in m.items()}
    print("  game metrics:", {k: round(x, 1) for k, x in v.items()})
    assert 75 <= v["fps_avg"] <= 85, v["fps_avg"]
    assert 60 <= v["fps_1pct_low"] < v["fps_avg"], v["fps_1pct_low"]
    assert 11.5 <= v["frametime_p99_ms"] <= 18, v["frametime_p99_ms"]
    assert 85 <= v["gpu_bound_pct"] <= 100, v["gpu_bound_pct"]
    assert abs(v["bench_duration_s"] - 120) <= 6 and v["bench_segments"] == 1
    # CPU and GPU metrics computed on the sub-frame behave
    assert 40 <= v["sustained_power_w"] <= 50, v["sustained_power_w"]
    assert 100 <= v["gpu_sustained_power_w"] <= 120, v["gpu_sustained_power_w"]
    assert "gpu_temp_max_c" in v and "sustained_clock_mhz" in v and "limiter_share_thermal_pct" in v
    # whole-recording mask for comparison: FPS must differ (menus 140 FPS)
    whole = M.compute_game_metrics(df, np.ones(len(df), bool))
    assert whole["fps_avg"][0] > v["fps_avg"] + 10
    # two segments
    d2 = frame("double", 1.0, 0)
    m2 = M.compute_game_metrics(d2, G.benchmark_mask(d2, G.detect_segments(d2)))
    assert m2["bench_segments"][0] == 2 and abs(m2["bench_duration_s"][0] - 210) <= 10
    # no FPS columns: frame metrics absent, CPU/GPU present; empty / short masks return {}
    nof = df.drop(columns=[c for c in df.columns if "FPS" in c or "Frame" in c or "Busy" in c])
    mn = M.compute_game_metrics(nof, mask)
    assert "fps_avg" not in mn and "gpu_sustained_power_w" in mn and "bench_duration_s" in mn
    assert M.compute_game_metrics(df, np.zeros(len(df), bool)) == {}
    assert M.compute_game_metrics(df, np.ones(5, bool)) == {}
    print("  compute_game_metrics ok")


# ---- storage ------------------------------------------------------------------------------------
def check_storage() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        conn = storage.connect(d / "a.db")
        sid = storage.create_session(conn, "Balanced", 22.0, True)
        other = storage.create_session(conn)
        assert storage.pop_command(conn, sid) is None
        a = storage.send_command(conn, sid, "game", "Cyberpunk 2077")
        b = storage.send_command(conn, sid, "mark_start")
        c = storage.send_command(conn, other, "finish")
        assert a < b < c
        try:
            storage.send_command(conn, sid, "bogus")
            raise AssertionError("bogus command accepted")
        except ValueError:
            pass
        p1 = storage.pop_command(conn, sid)
        assert p1["id"] == a and p1["cmd"] == "game" and p1["arg"] == "Cyberpunk 2077" and p1["consumed_at"]
        p2 = storage.pop_command(conn, sid)
        assert p2["id"] == b and p2["cmd"] == "mark_start" and p2["arg"] is None
        assert storage.pop_command(conn, sid) is None            # drained
        assert storage.pop_command(conn, other)["cmd"] == "finish"  # per-session queues
        t1 = storage.create_test(conn, sid, "game", "runs/1/x.csv", label="Cyberpunk 2077")
        t2 = storage.create_test(conn, sid, "idle", "runs/1/y.csv")       # old call signature
        rows = {t["id"]: t for t in storage.get_tests(conn, sid)}
        assert rows[t1]["label"] == "Cyberpunk 2077" and rows[t2]["label"] is None
        conn.close()

        # migration of a database created by the previous version (no label column / commands table)
        old = sqlite3.connect(d / "old.db")
        old.executescript("""
            CREATE TABLE sessions(id INTEGER PRIMARY KEY, started_at TEXT, ended_at TEXT, status TEXT,
              power_plan TEXT, ambient_c REAL, on_ac INTEGER, notes TEXT, abort_requested INTEGER DEFAULT 0);
            CREATE TABLE tests(id INTEGER PRIMARY KEY, session_id INTEGER, kind TEXT, started_at TEXT,
              ended_at TEXT, status TEXT, stop_reason TEXT, csv_path TEXT, score REAL);
            CREATE TABLE events(id INTEGER PRIMARY KEY, test_id INTEGER, t_s REAL, kind TEXT, message TEXT);
            CREATE TABLE metrics(test_id INTEGER, name TEXT, value REAL, unit TEXT, PRIMARY KEY(test_id, name));
            INSERT INTO sessions(id, started_at, status) VALUES (1, '2026-01-01T00:00:00', 'done');
            INSERT INTO tests(id, session_id, kind, status) VALUES (7, 1, 'idle', 'done');
        """)
        old.commit()
        old.close()
        for _ in range(2):  # idempotent
            conn = storage.connect(d / "old.db")
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(tests)").fetchall()]
            assert "label" in cols and cols.count("label") == 1
            assert conn.execute("SELECT name FROM sqlite_master WHERE name='commands'").fetchone()
            assert storage.get_tests(conn, 1)[0]["id"] == 7 and storage.get_tests(conn, 1)[0]["label"] is None
            storage.send_command(conn, 1, "end_game")
            assert storage.pop_command(conn, 1)["cmd"] == "end_game"
            storage.create_test(conn, 1, "game", None, "X")
            conn.close()
    print("  storage commands + migration ok")


# ---- report -------------------------------------------------------------------------------------
def check_report() -> None:
    df = frame("normal", 1.0, 0)
    rep = R.analyse_test({"id": None, "kind": "game", "label": "Synth", "status": "done"}, df, 22.0, None, [])
    titles = [f.title for f in rep.findings]
    print("  report findings:", titles)
    assert any(t.startswith("Benchmark detected") and "(auto)" in t for t in titles), titles
    assert any("FPS average" in t for t in titles) and any("GPU-bound" in t for t in titles), titles
    assert rep.extra["bench_detected"] and rep.extra["detection"] == "auto" and len(rep.extra["segments"]) == 1
    assert rep.verdict["cpu"] != "n/a" and rep.verdict["gpu"] != "n/a", rep.verdict
    labels = {r.key for r in rep.metric_rows}
    for k in ("fps_avg", "fps_1pct_low", "frametime_p99_ms", "gpu_bound_pct", "sustained_clock_mhz",
              "gpu_temp_max_c", "gpu_hotspot_max_c", "gpu_sustained_power_w", "sustained_power_w",
              "limiter_share_thermal_pct"):
        assert k in labels, (k, sorted(labels))
    assert rep.timeline is not None and "fps_avg" in rep.gpu_metrics and "sustained_power_w" in rep.cpu_metrics
    assert any(f.domain == "cpu" for f in rep.findings) and any(f.domain == "gpu" for f in rep.findings)
    # stored events win over fresh detection (manual marks)
    ev = [{"kind": "benchmark_start", "t_s": 90.0, "message": "Benchmark started at 1:30 (manual)"},
          {"kind": "benchmark_end", "t_s": 200.0, "message": "Benchmark ended at 3:20 (manual)"}]
    r2 = R.analyse_test({"id": None, "kind": "game", "status": "done"}, df, None, None, ev)
    assert r2.extra["segments"] == [[90.0, 200.0]] and r2.extra["detection"] == "manual"
    assert any("(manual)" in f.title and "1:30–3:20" in f.title for f in r2.findings), [f.title for f in r2.findings]
    # not detected -> whole in-game period + the hint
    menu = frame("normal", 1.0, 0).iloc[:80].copy()
    r3 = R.analyse_test({"id": None, "kind": "game", "status": "done"}, menu, None, None, [])
    assert not r3.extra["bench_detected"] and r3.extra["detection"] == "none"
    assert any(f.title.startswith("Benchmark not detected") and "manual marks" in f.title for f in r3.findings)
    assert r3.metric_rows and r3.gpu_metrics
    # garbage never raises
    r4 = R.analyse_test({"kind": "game", "status": "done"}, pd.DataFrame({"t_s": [0.0, 1.0, 2.0, 3.0]}), None, None, [])
    assert isinstance(r4.findings, list)
    print("  report (auto / stored marks / not detected) ok")


# ---- end to end ---------------------------------------------------------------------------------
def short_config(path: Path, **durations) -> None:
    cfg = config.load_config(path)
    cfg["durations"].update(idle_min_s=20, idle_max_s=40, cooldown_max_s=30, game_max_s=2000)
    cfg["durations"].update(durations)
    config.save_config(cfg, path)


def spawn(data: Path, cfg: Path, sid: int, variant: str = "normal") -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "throttleid.session", "--session-id", str(sid), "--tests", "idle",
         "--simulate", str(SAMPLE), "--time-scale", str(SCALE), "--data-dir", str(data),
         "--config", str(cfg), "--game-variant", variant],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def read_status(data: Path, sid: int) -> dict:
    try:
        return json.loads((data / "runs" / str(sid) / "status.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def wait_for(cond, timeout: float, what: str, every: float = 0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(every)
    raise AssertionError(f"timeout waiting for {what}")


def check_e2e_game() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        data = Path(d)
        cfg = data / "config.json"
        short_config(cfg)
        conn = storage.connect(data / "throttleid.db")
        sid = storage.create_session(conn, "Balanced", 22.0, True)
        p = spawn(data, cfg, sid)
        try:
            st = wait_for(lambda: (s := read_status(data, sid)).get("phase") == "awaiting_choice" and s, 90,
                          "awaiting_choice")
            assert st["kind"] == "awaiting" and st["awaiting_timeout_s"] == 1800 and st["awaiting_since"], st
            assert [t["kind"] for t in storage.get_tests(conn, sid)] == ["idle"]
            # nothing is recorded while awaiting: no new csv files, no new test rows
            time.sleep(1.0)
            assert [t["kind"] for t in storage.get_tests(conn, sid)] == ["idle"]
            assert len(list((data / "runs" / str(sid)).glob("*.csv"))) == 1
            storage.send_command(conn, sid, "game", "Test Game")
            seen_states, seen_segs = set(), []
            t0 = time.time()
            while time.time() - t0 < 120:
                s = read_status(data, sid)
                if s.get("kind") == "game":
                    seen_states.add(s.get("game_state"))
                    assert s.get("game_name") == "Test Game" and s["phase"] in ("running", "stopping"), s
                    if s.get("segments"):
                        seen_segs = s["segments"]
                if s.get("phase") == "awaiting_choice" and s.get("games_done") == 1:
                    break
                assert p.poll() is None, p.communicate()[0].decode(errors="replace")[-800:]
                time.sleep(0.05)
            else:
                raise AssertionError("game test did not finish")
            print("  game_state seen:", sorted(seen_states), "segments seen:", seen_segs)
            assert {"waiting_for_game", "in_game", "benchmark"} <= seen_states or {"in_game", "benchmark"} <= seen_states
            assert seen_segs
            tests = storage.get_tests(conn, sid)
            assert [t["kind"] for t in tests] == ["idle", "game", "cooldown"], [t["kind"] for t in tests]
            game = tests[1]
            assert game["label"] == "Test Game" and game["status"] == "done", game
            assert game["stop_reason"].startswith("game closed"), game["stop_reason"]
            assert (data / "runs" / str(sid) / "02_game.csv").exists()
            gdf = csvlog.load_hwinfo_csv(storage.abs_path(game["csv_path"], data))
            assert M.PM_FPS_COLS[0] in gdf.columns and len(gdf) > 250
            ev = storage.get_events(conn, game["id"])
            kinds = [e["kind"] for e in ev]
            print("  game events:", [(e["kind"], round(e["t_s"]), e["message"][:48]) for e in ev])
            for k in ("game_detected", "benchmark_start", "benchmark_end", "game_closed"):
                assert k in kinds, (k, kinds)
            bs = next(e for e in ev if e["kind"] == "benchmark_start")
            be = next(e for e in ev if e["kind"] == "benchmark_end")
            assert "(auto)" in bs["message"] and "(auto)" in be["message"]
            # recorded t_s runs 1 s per tick (virtual) and the trace's start offset jitters with machine load,
            # so judge relative to game detection: truth is a 120 s benchmark ~65 s after the game appears
            gd = next(e for e in ev if e["kind"] == "game_detected")["t_s"]
            rs, re_ = bs["t_s"] - gd, be["t_s"] - gd
            assert 50 <= rs <= 80 and 110 <= re_ - rs <= 140, (gd, bs["t_s"], be["t_s"])
            m = storage.get_metrics(conn, game["id"])
            print("  stored game metrics:", {k: round(v["value"], 1) for k, v in m.items() if k.startswith(("fps", "bench", "frame"))})
            assert m["bench_detected"]["value"] == 1.0
            assert 72 <= m["fps_avg"]["value"] <= 88 and "fps_1pct_low" in m and "frametime_p99_ms" in m
            assert 70 <= m["bench_start_s"]["value"] <= 100 and m["bench_end_s"]["value"] > m["bench_start_s"]["value"]
            assert "sustained_power_w" in m and "gpu_sustained_power_w" in m
            assert storage.get_tests(conn, sid)[2]["status"] in ("done", "failed")
            st = read_status(data, sid)
            assert st["kind"] == "awaiting" and st["games_done"] == 1
            # report on the stored session
            rep = R.analyse_session(conn, sid, data)
            gt = next(t for t in rep.tests if t.test["kind"] == "game")
            assert gt.extra["bench_detected"] and gt.extra["detection"] == "auto" and gt.verdict["gpu"] != "n/a"
            assert rep.verdict["gpu"] in ("ok", "limited", "throttle") and rep.verdict["cpu"] != "n/a"
            assert any("Test Game" in f.title for f in rep.findings), [f.title for f in rep.findings]
            storage.send_command(conn, sid, "finish")
            out, _ = p.communicate(timeout=60)
            assert p.returncode == 0, out.decode(errors="replace")[-800:]
            assert storage.get_session(conn, sid)["status"] == "done"
            assert read_status(data, sid)["phase"] == "done"
        finally:
            if p.poll() is None:
                p.kill()
        conn.close()
    print("  e2e game flow ok")


def check_e2e_marks() -> None:
    """Manual marks during a game test whose benchmark is invisible to the detector; end_game ends it."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        data = Path(d)
        cfg = data / "config.json"
        short_config(cfg)
        conn = storage.connect(data / "throttleid.db")
        sid = storage.create_session(conn)
        p = spawn(data, cfg, sid)
        try:
            wait_for(lambda: read_status(data, sid).get("phase") == "awaiting_choice", 90, "awaiting")
            storage.send_command(conn, sid, "game")           # no name -> "Game 1"
            wait_for(lambda: (read_status(data, sid).get("game_state") == "in_game"), 60, "in_game")
            wait_for(lambda: read_status(data, sid).get("elapsed_s", 0) > 50, 60, "t>50")
            storage.send_command(conn, sid, "mark_start")
            s = wait_for(lambda: (x := read_status(data, sid)).get("game_state") == "benchmark" and x, 30, "manual start")
            storage.send_command(conn, sid, "mark_end")
            wait_for(lambda: read_status(data, sid).get("game_state") == "in_game"
                     and read_status(data, sid).get("segments") and read_status(data, sid)["segments"][0][1], 30, "manual end")
            storage.send_command(conn, sid, "end_game")
            wait_for(lambda: (read_status(data, sid).get("games_done") == 1
                              and read_status(data, sid).get("phase") == "awaiting_choice"), 60, "back to awaiting")
            tests = storage.get_tests(conn, sid)
            game = next(t for t in tests if t["kind"] == "game")
            assert game["label"] == "Game 1" and game["stop_reason"] == "ended by user", game
            ev = storage.get_events(conn, game["id"])
            man = [e for e in ev if e["kind"].startswith("benchmark_")]
            assert [e["kind"] for e in man][:2] == ["benchmark_start", "benchmark_end"], man
            assert all("(manual)" in e["message"] for e in man[:2]), man
            storage.send_command(conn, sid, "finish")
            p.communicate(timeout=60)
            assert p.returncode == 0
        finally:
            if p.poll() is None:
                p.kill()
        conn.close()
    print("  e2e manual marks / end_game ok")


def check_e2e_timeout_and_abort() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        data = Path(d)
        # timeout: tiny awaiting_timeout_s -> session finishes "done" by itself, with an event
        cfg = data / "config.json"
        short_config(cfg, awaiting_timeout_s=10)
        conn = storage.connect(data / "throttleid.db")
        sid = storage.create_session(conn)
        p = spawn(data, cfg, sid)
        out, _ = p.communicate(timeout=120)
        assert p.returncode == 0, out.decode(errors="replace")[-800:]
        assert storage.get_session(conn, sid)["status"] == "done"
        ev = storage.get_events(conn, storage.get_tests(conn, sid)[-1]["id"])
        assert any(e["kind"] == "awaiting_timeout" for e in ev), ev
        assert read_status(data, sid)["phase"] == "done"
        # abort while awaiting
        cfg2 = data / "config2.json"
        short_config(cfg2)
        sid2 = storage.create_session(conn)
        p2 = spawn(data, cfg2, sid2)
        try:
            wait_for(lambda: read_status(data, sid2).get("phase") == "awaiting_choice", 90, "awaiting")
            storage.request_abort(conn, sid2)
            p2.communicate(timeout=60)
            assert p2.returncode == 0
            assert storage.get_session(conn, sid2)["status"] == "aborted"
            assert read_status(data, sid2)["phase"] == "aborted"
        finally:
            if p2.poll() is None:
                p2.kill()
        # abort during a game test
        sid3 = storage.create_session(conn)
        p3 = spawn(data, cfg2, sid3)
        try:
            wait_for(lambda: read_status(data, sid3).get("phase") == "awaiting_choice", 90, "awaiting")
            storage.send_command(conn, sid3, "game", "Aborted Game")
            wait_for(lambda: read_status(data, sid3).get("kind") == "game", 30, "game running")
            time.sleep(1.0)
            storage.request_abort(conn, sid3)
            p3.communicate(timeout=60)
            assert storage.get_session(conn, sid3)["status"] == "aborted"
            assert storage.get_tests(conn, sid3)[-1]["status"] == "aborted"
        finally:
            if p3.poll() is None:
                p3.kill()
        conn.close()
    print("  e2e timeout / abort (awaiting and in game) ok")


# ---- real recordings ------------------------------------------------------------------------------
FIXTURES = ROOT / "tests" / "fixtures" / "games"
# (file, benchmark start window, earliest end) from the real Cyberpunk 2077 and RDR2 runs
REAL_GAMES = [
    ("cyberpunk_s1.csv", (44.0, 56.0), 120.0),  # heavy menu, loading, then the benchmark
    ("cyberpunk_s2.csv", (50.0, 58.0), 125.0),
    ("rdr2_s1.csv", (100.0, 110.0), 370.0),     # ~105 s loading at low GPU load, 5 scenes with loading gaps
    ("rdr2_s2.csv", (108.0, 116.0), 375.0),
]


def check_real_games() -> None:
    """Replay real recordings, live (sample by sample) and with the whole-recording fallback, so the
    detector is not tuned to one game."""
    for name, (lo, hi), min_end in REAL_GAMES:
        df = csvlog.load_hwinfo_csv(FIXTURES / name)
        t_last = float(df["t_s"].iloc[-1])
        det, ev = feed_incremental(df, step=1)
        assert len(det.segments) == 1, (name, det.segments, ev)
        s0, s1 = det.segments[0]
        assert lo <= s0 <= hi, (name, "live start", s0)
        assert (t_last if s1 is None else s1) >= min_end, (name, "live end", s1)  # loading gaps bridged
        off = G.detect_offline(df)
        assert len(off) == 1 and lo - 3 <= off[0][0] <= hi + 3 and off[0][1] >= min_end, (name, "offline", off)
        print(f"  {name}: live {det.segments}, offline {off}")
    print("  real game recordings ok")


def main() -> None:
    t0 = time.time()
    print("detector")
    acc = check_detector()
    check_manual_and_closed()
    check_real_games()
    print("metrics")
    check_metrics()
    print("storage")
    check_storage()
    print("report")
    check_report()
    print("end-to-end (simulated)")
    check_e2e_game()
    check_e2e_marks()
    check_e2e_timeout_and_abort()
    print(f"check_game: all OK ({time.time() - t0:.0f}s, worst detection error {acc['worst_err_s']:.1f}s)")


if __name__ == "__main__":
    main()
