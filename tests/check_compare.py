"""Checks for thermal comparison metrics, engine, and chart options.
Run: ./venv/Scripts/python.exe tests/check_compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import metrics as M  # noqa: E402

DEG = M.DEG


def _make_df(n: int = 60, tctl: float = 85.0, cpu_w: float = 65.0, cpu_mhz: float = 4200.0,
             thermal_pct: float = 85.0, gpu_temp: float = 72.0, gpu_hot: float = 84.0,
             gpu_w: float = 120.0, gpu_mhz: float = 2100.0, gpu_thermal: float = 0.0) -> pd.DataFrame:
    full = lambda v: np.full(n, float(v))  # noqa: E731
    return pd.DataFrame({
        "t_s": np.arange(n, dtype=float),
        M.CPU_POWER: full(cpu_w),
        M.CPU_CLOCK: full(cpu_mhz),
        M.CPU_TCTL[0]: full(tctl),
        M.LIMITERS["thermal"]: full(thermal_pct),
        M.CPU_FAN: full(3100),
        M.GPU_POWER: full(gpu_w),
        M.GPU_CLOCK: full(gpu_mhz),
        M.GPU_TEMP: full(gpu_temp),
        M.GPU_HOTSPOT: full(gpu_hot),
        M.GPU_FAN: full(2800),
        M.GPU_PERF_THERMAL: full(gpu_thermal),
    })


def check_extra_metrics() -> None:
    df = _make_df(tctl=85.0, cpu_w=65.0, gpu_temp=72.0, gpu_hot=86.0, gpu_w=120.0)
    cm = M.compute_cpu_metrics(df, ambient_c=25.0)
    assert abs(cm["tctl_sustained_c"][0] - 85.0) < 1e-6
    assert abs(cm["tctl_delta_ambient_c"][0] - 60.0) < 1e-6
    assert abs(cm["cpu_fan_sustained_rpm"][0] - 3100.0) < 1e-6
    assert abs(cm["cpu_thermal_limit_pct"][0] - 0.0) < 1e-6
    assert "htc_throttle_pct" not in cm and "prochot_cpu_pct" not in cm  # not tracked by design

    pinned = M.compute_cpu_metrics(_make_df(tctl=100.0, thermal_pct=100.0), ambient_c=25.0)
    assert pinned["cpu_thermal_limit_pct"][0] > 99.0

    gm = M.compute_gpu_metrics(df, ambient_c=25.0)
    assert abs(gm["gpu_temp_sustained_c"][0] - 72.0) < 1e-6
    assert abs(gm["gpu_hotspot_sustained_c"][0] - 86.0) < 1e-6
    assert abs(gm["gpu_hotspot_delta_c"][0] - 14.0) < 1e-6
    assert abs(gm["gpu_fan_sustained_rpm"][0] - 2800.0) < 1e-6
    assert abs(gm["gpu_thermal_resistance_c_per_w"][0] - ((72.0 - 25.0) / 120.0)) < 1e-6
    # GPU pinned on its thermal limit: no thermal resistance (temperature is the controlled variable)
    gm_pinned = M.compute_gpu_metrics(_make_df(gpu_thermal=1.0), ambient_c=25.0)
    assert "gpu_thermal_resistance_c_per_w" not in gm_pinned
    assert "gpu_thermal_resistance_c_per_w" not in M.compute_gpu_metrics(df)  # no ambient -> none


def _tr(tid: int, kind: str, df: pd.DataFrame, timeline: list, label: str | None = None,
        extra: dict | None = None, ambient: float = 25.0, score: float | None = None):
    from throttleid import report as R
    cm = M.compute_cpu_metrics(df, ambient_c=ambient) if kind != "furmark" else {}
    gm = M.compute_gpu_metrics(df, ambient_c=ambient) if kind in ("furmark", "game") else {}
    verdict = {"cpu": "n/a", "gpu": "n/a"}
    if cm:
        verdict["cpu"] = "throttle" if any(i.domain == "cpu" and i.level == "throttle" for i in timeline) else (
            "limited" if any(i.domain == "cpu" and i.level == "limited" for i in timeline) else "ok"
        )
    if gm:
        verdict["gpu"] = "throttle" if any(i.domain == "gpu" and i.level == "throttle" for i in timeline) else (
            "limited" if any(i.domain == "gpu" and i.level == "limited" for i in timeline) else "ok"
        )
    return R.TestReport(
        test={"id": tid, "kind": kind, "status": "done", "label": label, "score": score},
        df=df, cpu_metrics=cm, gpu_metrics=gm, timeline=timeline,
        findings=[], verdict=verdict, metric_rows=[], events=[], extra=extra or {},
    )


def _sr(sid: int, tests: list, power_plan: str = "Balanced", ambient_c: float = 25.0,
        on_ac: int = 1, notes: str = ""):
    from throttleid import report as R
    return R.SessionReport(
        session={"id": sid, "power_plan": power_plan, "ambient_c": ambient_c, "on_ac": on_ac, "notes": notes},
        tests=tests, verdict={"cpu": "ok", "gpu": "ok"}, findings=[],
    )


def check_compare_reports() -> None:
    from throttleid import compare as C, report as R

    # 1) not limit-pinned: lower temperature at higher power is an improvement
    a = _tr(1, "prime95", _make_df(tctl=92.0, cpu_w=55.0), [R.Interval("cpu", "cpu_thermal", "throttle", 10.0, 40.0)])
    b = _tr(2, "prime95", _make_df(tctl=82.0, cpu_w=68.0), [R.Interval("cpu", "cpu_power", "limited", 10.0, 40.0)])
    cmp = C.compare_reports(_sr(1, [a]), _sr(2, [b]))
    assert cmp.overall_outcome == "improved"
    tc = cmp.tests[0]
    ba, bb = tc.breakdown["cpu"]
    assert ba.throttle_pct > bb.throttle_pct
    assert tc.breakdown["gpu"] == (None, None) or tc.breakdown["gpu"][0].throttle_pct == 0.0
    assert {d.key: d for d in tc.deltas}["sustained_power_w"].outcome == "improved"

    # 2) both pinned at TjMax (the real repaste case): same temperature, more W/MHz -> improved,
    #    temperature delta must be "neutral", not "unchanged"-drives-the-verdict
    a = _tr(1, "cinebench", _make_df(tctl=100.2, thermal_pct=100.0, cpu_w=64.0, cpu_mhz=4148.0), [])
    b = _tr(2, "cinebench", _make_df(tctl=100.2, thermal_pct=100.0, cpu_w=83.0, cpu_mhz=4376.0), [])
    cmp = C.compare_reports(_sr(1, [a]), _sr(2, [b]))
    tc = cmp.tests[0]
    assert tc.regime["cpu"] == "at_limit"
    by = {d.key: d for d in tc.deltas}
    assert by["tctl_sustained_c"].outcome == "neutral"
    assert by["sustained_power_w"].outcome == "improved"
    assert cmp.overall_outcome == "improved"

    # 3) frozen PresentMon in one run -> FPS "not_comparable", never "regressed"
    ga = _tr(1, "game", _make_df(), [], label="RDR2",
             extra={"bench_detected": True, "analysed_from_s": 0.0, "analysed_to_s": 59.0})
    gb = _tr(2, "game", _make_df(), [], label="RDR2",
             extra={"bench_detected": True, "analysed_from_s": 0.0, "analysed_to_s": 59.0})
    ga.gpu_metrics.update({"fps_avg": (526.5, "FPS"), "fps_frozen_pct": (90.5, "%")})
    gb.gpu_metrics.update({"fps_avg": (113.1, "FPS"), "fps_frozen_pct": (0.0, "%"), "fps_rtss_pct": (100.0, "%")})
    cmp = C.compare_reports(_sr(1, [ga]), _sr(2, [gb]))
    fps = {d.key: d for d in cmp.tests[0].deltas}["fps_avg"]
    assert fps.outcome == "not_comparable" and "frozen" in fps.note

    # 4) pairing: repeated games pair by occurrence; unmatched tests are kept
    a1, a2 = _tr(1, "game", _make_df(), [], label="CP"), _tr(2, "game", _make_df(), [], label="CP")
    b1 = _tr(3, "game", _make_df(), [], label="CP")
    bf = _tr(4, "furmark", _make_df(), [])
    cmp = C.compare_reports(_sr(1, [a1, a2]), _sr(2, [b1, bf]))
    pairs = [(t.kind, t.occurrence, t.test_a is not None, t.test_b is not None) for t in cmp.tests]
    assert ("game", 0, True, True) in pairs and ("game", 1, True, False) in pairs
    assert ("furmark", 0, False, True) in pairs

    # 5) context warnings
    w = C.context_warnings({"power_plan": "Balanced", "on_ac": 1, "ambient_c": 22.0, "notes": "tests=idle,cinebench"},
                           {"power_plan": "Performance", "on_ac": 1, "ambient_c": 27.0, "notes": "tests=idle,cinebench,game"})
    assert len(w) == 3  # power plan, ambient, test set


def check_real_sessions() -> None:
    """Smoke test only (real DB, read-only): runs end to end, no outcome assertions."""
    from throttleid import compare as C, storage
    db = ROOT / "data" / "throttleid.db"
    if not db.exists():
        return
    conn = storage.connect(db)
    try:
        sids = sorted(r["id"] for r in storage.list_sessions(conn))
        if len(sids) >= 2:
            cmp = C.compare_sessions(conn, sids[0], sids[-1], ROOT / "data")
            assert cmp.tests and cmp.overall_outcome in {"improved", "regressed", "mixed", "unchanged"}
    finally:
        conn.close()


def check_compare_charts() -> None:
    from throttleid.ui import charts
    df_a, df_b = _make_df(n=40, tctl=90.0), _make_df(n=40, tctl=80.0)
    opts = charts.build_compare_options(
        charts.CPU_SERIES, ["MHz", "W", f"{DEG}C", "%"],
        [{}, {}, {}, {"min": 0, "scale": False}], label_a="Run #1", label_b="Run #2")
    ivs_a = [[5.0, 25.0, False, "throttle"]]
    ivs_b = [[10.0, 30.0, False, "limited"]]
    charts.fill_compare(opts, charts.CPU_SERIES, df_a, ivs_a, None, df_b, ivs_b, None)

    names = [s["name"] for s in opts["series"]]
    assert "Run #1 · Tctl [°C]" in names and "Run #2 · Tctl [°C]" in names
    legend_names = {x["name"] if isinstance(x, dict) else x for x in opts["legend"]["data"]}
    assert {"Run #1", "Run #2"} <= legend_names
    assert not [s for s in opts["series"] if s.get("band") and not s.get("strip")], "plots carry no shading"
    # thermal / STAPM / limited never overlap in the strip (overlaps blended into extra shades)
    o3 = charts.build_compare_options(charts.CPU_SERIES, ["MHz", "W", f"{DEG}C", "%"], [{}, {}, {}, {}], "A", "B")
    ivs = [[0, 40, False, "throttle", "cpu_thermal"], [30, 70, False, "throttle", "cpu_stapm"],
           [60, 90, False, "limited", "cpu_power"]]
    charts.fill_compare(o3, charts.CPU_SERIES, df_a, ivs, None, df_b, [], None)
    areas = {s["band"]: [(a["xAxis"], b["xAxis"]) for a, b in s["markArea"]["data"]]
             for s in o3["series"] if s.get("strip")}
    assert areas["throttle"] == [(0.0, 40.0)] and areas["power"] == [(40.0, 70.0)] and areas["limited"] == [(70.0, 90.0)], areas
    strip = [s for s in opts["series"] if s.get("band") and s.get("strip")]
    by = {s["band"]: s["markArea"]["data"] for s in strip}
    assert len(by["throttle"]) == 1 and len(by["limited"]) == 1
    (a0, a1), = by["throttle"]
    assert a0["yAxis"] == 1.34 and a1["yAxis"] == 1.92      # run A lane (top), above its benchmark bar
    (b0, b1), = by["limited"]
    assert b0["yAxis"] == 0.34 and b1["yAxis"] == 0.92      # run B lane (bottom), above its benchmark bar
    opts2 = charts.build_compare_options(charts.CPU_SERIES, ["MHz", "W", f"{DEG}C", "%"],
                                         [{}, {}, {}, {}], label_a="A", label_b="B")
    charts.fill_compare(opts2, charts.CPU_SERIES, df_a, [], None, df_b, [], None, offset_a=9.0)
    first_a = next(s for s in opts2["series"] if s["name"].startswith("A · "))["data"][0][0]
    assert first_a == -9.0


def check_compare_route() -> None:
    """Start live_app.py on a free port with a temp THROTTLEID_DATA_DIR and GET /compare/1/2."""
    import os
    import shutil
    import socket
    import subprocess
    import tempfile
    import time
    import urllib.request
    from throttleid import storage

    tmp = Path(tempfile.mkdtemp(prefix="tid_cmp_"))
    try:
        conn = storage.connect(tmp / "throttleid.db")
        s1 = storage.create_session(conn, "Balanced", 25.0, True, "tests=idle,cinebench")
        s2 = storage.create_session(conn, "Balanced", 25.0, True, "tests=idle,cinebench")
        for sid, tctl, cpu_w in ((s1, 92.0, 58.0), (s2, 84.0, 70.0)):
            rdir = tmp / "runs" / str(sid)
            rdir.mkdir(parents=True, exist_ok=True)
            csv_p = rdir / "02_cinebench.csv"
            df = _make_df(n=20, tctl=tctl, cpu_w=cpu_w)
            df.to_csv(csv_p, index=False, encoding="windows-1252")
            tid = storage.create_test(conn, sid, "cinebench", storage.rel_path(csv_p, tmp))
            storage.finish_test(conn, tid, "done", "finished", score=15000.0 + sid * 500.0)
            storage.finish_session(conn, sid, "done")
        conn.close()

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        env = {**os.environ, "THROTTLEID_PORT": str(port), "THROTTLEID_DATA_DIR": str(tmp)}
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "live_app.py")],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            deadline = time.time() + 15.0
            html = ""
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise AssertionError(f"live_app exited early: {proc.stdout.read()}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/compare/{s1}/{s2}", timeout=5) as r:
                        assert r.status == 200
                        html = r.read().decode("utf-8", errors="replace")
                        break
                except OSError:
                    time.sleep(0.3)
            assert html, "timeout waiting for /compare/1/2"
            assert "Traceback" not in html
        finally:
            proc.terminate()
            try:
                out, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
            assert "Traceback" not in out, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    check_extra_metrics()
    check_compare_reports()
    check_compare_charts()
    check_real_sessions()
    check_compare_route()
    print("OK")
