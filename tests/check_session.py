"""End-to-end check of throttleid.session (simulated) and the Live Test page.
Run: python tests/check_session.py
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import config, csvlog, storage  # noqa: E402

SAMPLE = ROOT / "files" / "cinebench_30_min.CSV"
LEGACY = dict(encoding="windows-1252", skipfooter=2, engine="python",
              true_values=["Yes"], false_values=["No"])
SCALE = 20


def short_config(path: Path) -> None:
    cfg = config.load_config(path)
    cfg["durations"].update(idle_min_s=20, idle_max_s=40, cinebench_s=60, prime95_min_s=60,
                            prime95_max_s=120, prime95_no_stapm_s=100, furmark_min_s=60,
                            furmark_max_s=90, cooldown_max_s=30, steady_window_s=30)
    config.save_config(cfg, path)


def spawn(data: Path, cfg: Path, sid: int, tests: str = "idle,cinebench,prime95,furmark") -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "throttleid.session", "--session-id", str(sid), "--tests", tests, "--no-await",
         "--simulate", str(SAMPLE), "--time-scale", str(SCALE), "--data-dir", str(data),
         "--config", str(cfg)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def dummy_procs() -> list[int]:
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cl = p.info["cmdline"] or []
        if len(cl) >= 3 and cl[1] == "-c" and "time.sleep" in cl[2]:
            out.append(p.info["pid"])
    return out


def check_full(conn, sid: int, data: Path) -> None:
    sess = storage.get_session(conn, sid)
    assert sess["status"] == "done", sess
    tests = storage.get_tests(conn, sid)
    kinds = [t["kind"] for t in tests]
    assert kinds == ["idle", "cinebench", "cooldown", "prime95", "cooldown", "furmark", "cooldown"], kinds
    for t in tests:
        assert t["status"] in ("done", "failed"), t
        assert t["stop_reason"], t
        path = storage.abs_path(t["csv_path"], data)
        assert path.exists(), path
        df = csvlog.load_hwinfo_csv(path)
        assert len(df) >= (1 if t["kind"] == "cooldown" else 5) and "t_s" in df.columns, (t["kind"], len(df))
        legacy = pd.read_csv(path, **LEGACY)
        assert len(legacy) == len(df) and "Date" in legacy.columns
    by = {t["kind"]: t for t in tests if t["kind"] != "cooldown"}
    assert by["idle"]["status"] == "done"
    assert by["cinebench"]["status"] == "done"
    pm = storage.get_metrics(conn, by["prime95"]["id"])
    assert "sustained_power_w" in pm, list(pm)
    fm = storage.get_metrics(conn, by["furmark"]["id"])
    assert any(k.startswith("gpu_") for k in fm), list(fm)
    assert storage.get_metrics(conn, by["idle"]["id"]).get("idle_tctl_c")
    n_events = sum(len(storage.get_events(conn, t["id"])) for t in tests)
    assert n_events > 0, "no events recorded"
    st = json.loads((data / "runs" / str(sid) / "status.json").read_text("utf-8"))
    assert st["session_id"] == sid and "phase" in st and "target_s" in st
    assert (data / "runs" / str(sid) / "session.log").exists()
    print("  tests:", [(t["kind"], t["status"], t["stop_reason"]) for t in tests])
    print("  events:", n_events, "| prime95 metrics:", len(pm), "| furmark metrics:", len(fm))


def check_abort(conn, data: Path, cfg: Path) -> None:
    sid = storage.create_session(conn, "test", 22.0, True)
    p = spawn(data, cfg, sid)
    time.sleep(6)
    storage.request_abort(conn, sid)
    p.wait(timeout=60)
    sess = storage.get_session(conn, sid)
    assert sess["status"] == "aborted", sess
    tests = storage.get_tests(conn, sid)
    assert tests and tests[-1]["status"] == "aborted", tests
    time.sleep(1)
    assert not dummy_procs(), f"leftover dummy loads: {dummy_procs()}"
    print("  abort ok, last test:", tests[-1]["kind"])


def check_page(data: Path, sid: int) -> None:
    """The Streamlit page is now only a pointer to the NiceGUI dashboard (live_app.py)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "4_Live_Test.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("live_app.py" in i.value for i in at.info), [i.value for i in at.info]
    print("  streamlit pointer page ok")


def main() -> None:
    t0 = time.time()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        data = Path(d)
        cfg = data / "config.json"
        short_config(cfg)
        conn = storage.connect(data / "throttleid.db")
        sid = storage.create_session(conn, "Balanced", 22.0, True)
        p = spawn(data, cfg, sid)
        out, _ = p.communicate(timeout=600)
        print("session exit", p.returncode, out.decode(errors="replace")[-500:])
        assert p.returncode == 0
        check_full(conn, sid, data)
        e2e = time.time() - t0
        check_abort(conn, data, cfg)
        check_page(data, sid)
        conn.close()
    print(f"e2e session runtime {e2e:.1f}s, total {time.time() - t0:.1f}s")
    print("check_session: all OK")


if __name__ == "__main__":
    main()
