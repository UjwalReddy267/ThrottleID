"""Checks for RTSS frame-rate support: shared-memory parsing, game-process choice, RTSS-first FPS
merging with PresentMon fallback, game metrics and charts. Plain asserts; run:
    ./venv/Scripts/python.exe tests/check_rtss.py
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from throttleid import metrics as M  # noqa: E402
from throttleid import rtss as R  # noqa: E402
from throttleid.hwinfo_sm import Snapshot, add_rtss  # noqa: E402
from throttleid.ui import charts  # noqa: E402

ENTRY = 12416  # entry size of RTSS 7.3 (v2.21); parser must honour the header value


def make_buf(apps: list[tuple], entry_size: int = ENTRY, version: int = 0x00020015) -> bytes:
    """apps: (pid, name, time0, time1, frames, frame_time_us)."""
    off = 4096
    buf = bytearray(off + entry_size * max(len(apps), 1))
    struct.pack_into("<4sIIII", buf, 0, b"SSTR", version, entry_size, off, len(apps))
    for i, (pid, name, t0, t1, frames, ft) in enumerate(apps):
        R.APP_FMT.pack_into(buf, off + i * entry_size, pid, name.encode("cp1252"), 0, t0, t1, frames, ft)
    return bytes(buf)


def check_parse_and_pick() -> None:
    now = 1_000_000
    apps = [(10, r"C:\Program Files\Google\Chrome\chrome.exe", now - 1000, now - 50, 165, 6060),
            (20, r"D:\Games\Cyberpunk 2077\bin\x64\Cyberpunk2077.exe", now - 1031, now - 797 + 797, 50, 19507),
            (30, "steam_overlay_old.exe", now - 99_000, now - 98_000, 60, 16000),  # stale
            (0, "", 0, 0, 0, 0)]
    entries = R.parse_entries(make_buf(apps))
    assert [e.name for e in entries] == ["chrome.exe", "Cyberpunk2077.exe", "steam_overlay_old.exe"], entries
    # foreground game wins
    r = R.pick(entries, now, 20)
    assert r and r.process == "Cyberpunk2077.exe" and abs(r.fps - 1000 * 50 / 1031) < 1e-6
    assert abs(r.frame_time_ms - 19.507) < 1e-9
    # browser in the foreground (dashboard checked mid-benchmark) -> still the game
    assert R.pick(entries, now, 10).process == "Cyberpunk2077.exe"
    # no foreground match (e.g. our terminal): known non-games are skipped, stale entries ignored
    r = R.pick(entries, now, 999)
    assert r and r.process == "Cyberpunk2077.exe", r
    only_stale = [e for e in entries if e.pid == 30]
    assert R.pick(only_stale, now, None) is None
    assert R.pick([e for e in entries if e.pid == 10], now, None) is None  # browser only, not foreground
    # tick-count wrap: time1 just before the wrap, now just after
    wrap = [R.AppEntry(5, "game.exe", 0xFFFFFF00 - 1000, 0xFFFFFF00, 60, 0)]
    r = R.pick(wrap, 0x100, None)
    assert r and abs(r.fps - 60.0) < 1e-6 and abs(r.frame_time_ms - 1000 / 60) < 1e-9
    # bad signature / old version / short buffer -> no entries
    assert R.parse_entries(b"\0" * 10) == []
    bad = bytearray(make_buf(apps)); bad[0:4] = b"XXXX"
    assert R.parse_entries(bytes(bad)) == []
    assert R.parse_entries(make_buf(apps, version=0x00010000)) == []
    print("parse/pick ok")


def check_snapshot_columns() -> None:
    snap = Snapshot(1.0, ["GPU Power [W]"], [100.0], ["GPU [#0]"], ["W"])
    s = add_rtss(snap, R.RtssReading(90.5, 11.0, "game.exe", 1))
    assert s.columns == ["GPU Power [W]", M.RTSS_FPS, M.RTSS_FRAME_TIME] and s.values[1:] == [90.5, 11.0]
    s = add_rtss(snap, None)
    assert s.columns[1:] == [M.RTSS_FPS, M.RTSS_FRAME_TIME] and all(math.isnan(v) for v in s.values[1:])
    assert len(s.columns) == len(s.values) == len(s.sensor_names) == len(s.units)
    print("snapshot columns ok")


def game_frame(n: int = 60, rtss: bool = True, rtss_gap: tuple[int, int] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    t = np.arange(n, dtype=float)
    pm = np.r_[rng.normal(140, 3, 10), [169.1] * (n - 10)]          # PresentMon freezes after 10 s
    busy = np.r_[rng.normal(3, 0.2, 10), [3.2] * (n - 10)]
    pm_ft = np.r_[1000 / pm[:10], [5.4] * (n - 10)]
    df = pd.DataFrame({"t_s": t, M.PM_FPS_COLS[0]: pm, "GPU Busy [ms]": busy, "Frame Time [ms]": pm_ft,
                       M.GPU_POWER: 110.0, M.CPU_POWER: 50.0})
    if rtss:
        fps = rng.normal(80, 2, n)
        ft = 1000 / fps
        if rtss_gap:
            fps[rtss_gap[0]:rtss_gap[1]] = np.nan
            ft[rtss_gap[0]:rtss_gap[1]] = np.nan
        df[M.RTSS_FPS], df[M.RTSS_FRAME_TIME] = fps, ft
    return df


def check_merge_and_metrics() -> None:
    mask = np.ones(60, dtype=bool)
    # RTSS everywhere: RTSS values win, frozen PresentMon is irrelevant
    df = game_frame()
    fr = M.frame_rate(df)
    assert np.allclose(fr, df[M.RTSS_FPS].to_numpy())
    m = M.compute_game_metrics(df, mask)
    assert 75 < m["fps_avg"][0] < 85 and m["fps_rtss_pct"][0] == 100.0, m
    assert m["fps_frozen_pct"][0] == 0.0, m  # covered by RTSS
    assert 11 < m["frametime_p99_ms"][0] < 14, m["frametime_p99_ms"]
    # RTSS gap 0..10 is filled by live PresentMon (~140); the frozen PresentMon tail is never used
    df = game_frame(rtss_gap=(0, 10))
    fr = M.frame_rate(df)
    assert np.all(fr[:10] > 120) and np.all(fr[10:] < 100), fr
    m = M.compute_game_metrics(df, mask)
    assert abs(m["fps_rtss_pct"][0] - 100 * 50 / 60) < 1e-9
    # RTSS gap inside the frozen PresentMon stretch -> those samples have no FPS at all
    df = game_frame(rtss_gap=(30, 45))
    fr = M.frame_rate(df)
    assert np.isnan(fr[30:45]).all() and np.isfinite(fr[:30]).all()
    m = M.compute_game_metrics(df, mask)
    assert abs(m["fps_frozen_pct"][0] - 25.0) < 1e-9, m["fps_frozen_pct"]
    # no RTSS column at all (old logs / RTSS not running): PresentMon only, frozen part dropped
    df = game_frame(rtss=False)
    m = M.compute_game_metrics(df, mask)
    # PresentMon froze after 10 of 60 s: 17% valid samples are too few for a fair average (RDR2 case)
    assert "fps_rtss_pct" not in m and "fps_avg" not in m, m
    assert abs(m["fps_frozen_pct"][0] - 100 * 50 / 60) < 1e-9
    # frozen for only part of the run: the live part is averaged
    m = M.compute_game_metrics(df.iloc[:13].reset_index(drop=True), np.ones(13, dtype=bool))
    assert 130 < m["fps_avg"][0] < 150, m
    print("merge/metrics ok")


def check_report_and_chart() -> None:
    from throttleid import report
    m = M.compute_game_metrics(game_frame(), np.ones(60, dtype=bool))
    F = report._game_findings(m, [[0.0, 59.0]], "auto", 59.0)
    fps = next(f for f in F if "FPS average" in f.title)
    assert "source: RTSS" in fps.detail, fps.detail
    assert not any("PresentMon readings frozen" in f.title for f in F)
    m = M.compute_game_metrics(game_frame(rtss=False), np.ones(60, dtype=bool))
    F = report._game_findings(m, [[0.0, 59.0]], "auto", 59.0)
    assert any("PresentMon readings frozen" in f.title and "RTSS" in f.detail for f in F)
    assert not any("FPS average" in f.title for f in F)  # 83% frozen: no average reported
    m = M.compute_game_metrics(game_frame(rtss=False).iloc[:13].reset_index(drop=True), np.ones(13, dtype=bool))
    F = report._game_findings(m, [[0.0, 12.0]], "auto", 12.0)
    assert "source: PresentMon" in next(f for f in F if "FPS average" in f.title).detail
    # chart: FPS series follows the merged rate; legend name is plain "FPS"
    df = game_frame(rtss_gap=(0, 10))
    assert charts.has_fps(df) and charts.has_fps(game_frame(rtss=False))
    opts = charts.gpu_game_options()
    charts.fill(opts, charts.GPU_GAME_SERIES, df, 0, [], [[20.0, 50.0]])
    item = next(it for it in opts["series"] if it["name"] == "FPS")
    vals = [v for _t, v in item["data"]]
    assert all(v > 120 for v in vals[:10]) and all(v < 100 for v in vals[10:]), vals[:14]
    print("report/chart ok")


if __name__ == "__main__":
    check_parse_and_pick()
    check_snapshot_columns()
    check_merge_and_metrics()
    check_report_and_chart()
    print("check_rtss: all OK")
