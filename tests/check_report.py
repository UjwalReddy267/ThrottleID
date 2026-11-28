"""Checks for throttleid.report (plain asserts). Run: venv/Scripts/python.exe tests/check_report.py"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import metrics as M, report as R, storage  # noqa: E402
from throttleid.csvlog import load_hwinfo_csv  # noqa: E402

DATA = ROOT / "data"
DEG = M.DEG
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def show(rep: R.SessionReport) -> None:
    s = rep.session
    print(f"\n=== Session {s.get('id')} [{s.get('status')}] plan={s.get('power_plan')} ambient={s.get('ambient_c')}")
    print("verdict:", rep.verdict, "| summary:", rep.summary)
    print("session findings:")
    for f in rep.findings:
        print(f"  [{f.level:8s}] {f.domain}: {f.title}\n      {f.detail}")
    for t in rep.tests:
        show_test(t)


def show_test(t: R.TestReport) -> None:
    print(f"\n--- test {t.test.get('id')} {t.test.get('kind')} ({t.test.get('status')}) verdict={t.verdict} "
          f"rows={len(t.df)} timeline={len(t.timeline)}")
    for i in t.timeline[:6]:
        print(f"    interval {i.kind}/{i.level} {i.start_s:.0f}-{i.end_s:.0f}s")
    for f in t.findings:
        print(f"  [{f.level:8s}] {f.domain}: {f.title}\n      {f.detail}")
    for r in t.metric_rows:
        print(f"    {r.status:7s} {r.label}: {r.value:.2f} {r.unit}  -- {r.meaning}")


def check_real() -> None:
    db = DATA / "throttleid.db"
    if not db.exists():
        print("SKIP real data: no db")
        return
    # Read-only connection (do not touch the DB or WAL).
    import sqlite3
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = storage._dict_factory
    ids = [r["id"] for r in conn.execute("SELECT id FROM sessions ORDER BY id")]
    for sid in ids:
        t0 = time.perf_counter()
        rep = R.analyse_session(conn, sid, DATA)
        dt = time.perf_counter() - t0
        show(rep)
        print(f"(analysed in {dt:.2f}s)")
        # ids are reused after deletions, so recognise the full real suite by its shape, not its id
        full = ["idle", "cinebench", "cooldown", "prime95", "cooldown", "furmark", "cooldown"]
        if [t.test["kind"] for t in rep.tests] == full and rep.summary.get("status") == "done":
            assert rep.verdict["cpu"] == "throttle", rep.verdict
            assert any(re.search(r"TjMax|thermal", f.title + f.detail, re.I) for f in rep.findings)
            assert len(rep.findings) <= 8 and rep.tests and len(rep.tests) == 7
            assert dt < 3.0, f"too slow: {dt:.2f}s"
            kinds = [t.test["kind"] for t in rep.tests]
            assert kinds == ["idle", "cinebench", "cooldown", "prime95", "cooldown", "furmark", "cooldown"]
            assert all(t.metric_rows for t in rep.tests), "every test should have metric rows"
            assert rep.verdict["gpu"] in ("throttle", "limited", "ok")
            cool = [t for t in rep.tests if t.test["kind"] == "cooldown"][0]
            assert any("cool" in f.title.lower() for f in cool.findings), cool.findings
    missing = R.analyse_session(conn, 9999, DATA)
    assert missing.tests == [] and missing.verdict == {"cpu": "n/a", "gpu": "n/a"}
    conn.close()


import re  # noqa: E402


def synth(kind: str, fname: str, sid: int = 0) -> R.TestReport:
    df = load_hwinfo_csv(ROOT / "files" / fname)
    rep = R.analyse_test({"id": None, "kind": kind, "status": "done", "csv_path": fname}, df, ambient_c=26.0)
    print(f"\n##### synthetic {kind}: {fname}")
    show_test(rep)
    return rep


def check_samples() -> None:
    for fn in ("Cinebench_10_min_pre.CSV", "Cinbench_10_min_post.CSV"):
        rep = synth("cinebench", fn)
        titles = " ".join(f.title for f in rep.findings)
        assert rep.verdict["cpu"] in ("throttle", "limited", "ok")
        assert rep.cpu_metrics and rep.metric_rows
    rep = synth("prime95", "cinebench_30_min.CSV")
    assert rep.verdict["cpu"] == "throttle", rep.verdict
    assert any("STAPM" in f.title for f in rep.findings), [f.title for f in rep.findings]
    rep = synth("furmark", "Cyberpunk_17-11-2026.CSV")
    assert rep.gpu_metrics, "gpu metrics expected"
    assert rep.verdict["gpu"] in ("throttle", "limited", "ok") and rep.verdict["cpu"] == "n/a"
    assert any(f.domain == "gpu" for f in rep.findings)


def frame(n: int = 60) -> pd.DataFrame:
    t = np.arange(n, dtype=float)
    return pd.DataFrame({
        "t_s": t, M.CPU_POWER: np.full(n, 60.0), M.LIMITERS["thermal"]: np.zeros(n),
        M.LIMITERS["ppt_slow"]: np.zeros(n), M.GPU_POWER: np.zeros(n), M.GPU_PERF_THERMAL: np.zeros(n),
        M.GPU_PERF_POWER: np.zeros(n)})


def check_timeline() -> None:
    df = frame()
    df.loc[10:19, M.LIMITERS["thermal"]] = 100      # 10 s run
    df.loc[25:26, M.LIMITERS["thermal"]] = 100      # 2 s run: dropped
    df.loc[30:31, M.LIMITERS["thermal"]] = 100      # two runs separated by one gap sample -> separate
    df.loc[33:36, M.LIMITERS["thermal"]] = 100
    df.loc[40:50, M.LIMITERS["ppt_slow"]] = 99      # limited
    df.loc[0:5, M.GPU_PERF_THERMAL] = 1             # GPU flag while GPU idle -> gated out
    df.loc[40:50, M.GPU_POWER] = 80.0
    df.loc[42:48, M.GPU_PERF_POWER] = 1
    iv = R.throttle_timeline(df)
    by = {}
    for i in iv:
        by.setdefault(i.kind, []).append((i.start_s, i.end_s, i.level))
    print("\ntimeline synth:", by)
    assert by["cpu_thermal"] == [(10.0, 20.0, "throttle"), (33.0, 37.0, "throttle")], by
    assert by["cpu_power"] == [(40.0, 51.0, "limited")], by
    assert "gpu_thermal" not in by, "GPU thermal flag must be gated by GPU load"
    assert by["gpu_power"] == [(42.0, 49.0, "limited")], by
    # merging with a lower min_len
    iv2 = R.throttle_timeline(df, min_len_s=2.0)
    assert (25.0, 27.0, "throttle") in [(i.start_s, i.end_s, i.level) for i in iv2 if i.kind == "cpu_thermal"]
    # power gate: ppt at <20 W package power is ignored
    df2 = df.copy()
    df2[M.CPU_POWER] = 10.0
    assert not [i for i in R.throttle_timeline(df2) if i.kind == "cpu_power"]
    # missing columns / empty frames never raise
    assert R.throttle_timeline(pd.DataFrame()) == []
    assert R.throttle_timeline(pd.DataFrame({"t_s": [0.0, 1.0]})) == []
    r = R.analyse_test({"kind": "prime95", "status": "done"}, pd.DataFrame(), None, None, None)
    assert r.findings and r.findings[0].level == "error"


def check_missing_files() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        conn = storage.connect(tmp / "t.db")
        sid = storage.create_session(conn, "Balanced", 25.0, True)
        storage.create_test(conn, sid, "idle", "runs/x/none.csv")
        tid = storage.create_test(conn, sid, "prime95", "runs/x/none2.csv")
        storage.finish_test(conn, tid, "failed", "boom")
        storage.add_event(conn, tid, 5.0, "prime95_error", "FATAL ERROR: rounding")
        rep = R.analyse_session(conn, sid, tmp)
        print("\nmissing-file session verdict:", rep.verdict, [f.title for f in rep.findings])
        assert rep.verdict == {"cpu": "n/a", "gpu": "n/a"}
        assert any(f.level == "error" for f in rep.findings)
        conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    check_timeline()
    check_missing_files()
    check_samples()
    check_real()
    print("\nOK")
