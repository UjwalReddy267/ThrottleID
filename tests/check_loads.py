"""Plain-assert checks for config, loads and preflight. Run: python tests/check_loads.py"""
import csv
import sys
import tempfile
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import config, loads, preflight  # noqa: E402


def test_config() -> None:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sub" / "config.json"
        assert config.load_config(p) == config.DEFAULTS
        cfg = config.load_config(p)
        cfg["tools"]["prime95"] = r"C:\x\prime95.exe"
        cfg["thresholds"]["limit_active_pct"] = 95
        config.save_config(cfg, p)
        back = config.load_config(p)
        assert back["tools"]["prime95"] == r"C:\x\prime95.exe"
        assert back["thresholds"]["limit_active_pct"] == 95
        assert back["thresholds"]["cooldown_delta_c"] == 3.0  # default kept
        assert back["prime95"]["min_fft_k"] == 36
        p.write_text('{"durations": {"cinebench_s": 300}}')
        m = config.load_config(p)
        assert m["durations"]["cinebench_s"] == 300 and m["durations"]["idle_min_s"] == 120
        assert config.DEFAULTS["durations"]["cinebench_s"] == 600  # defaults not mutated
    assert config.DATA_DIR == ROOT / "data"


def test_dummy() -> None:
    ld = loads.make_load("dummy", config.DEFAULTS, duration_s=30)
    assert not ld.is_running()
    ld.start()
    assert ld.is_running() and ld.pid and ld.started_at
    ld.stop()
    assert not ld.is_running()
    ld.stop()  # idempotent
    short = loads.make_load("dummy", config.DEFAULTS, duration_s=0.3)
    short.start()
    time.sleep(1.5)
    assert not short.is_running()
    assert short.result()["exit_code"] == 0
    short.stop()  # already exited: no raise
    try:
        loads.make_load("cinebench", config.DEFAULTS, exe=r"C:\nope\Cinebench.exe").start()
        raise AssertionError("expected LoadError")
    except loads.LoadError as e:
        assert "not found" in str(e)


def test_tree_kill() -> None:
    with tempfile.TemporaryDirectory() as d:
        pidfile = Path(d) / "child.pid"
        code = (
            "import subprocess,sys,time;"
            "c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
            f"open(r'{pidfile}','w').write(str(c.pid));time.sleep(60)"
        )
        ld = loads.DummyLoad(config.DEFAULTS, code=code)
        ld.start()
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.1)
        child = int(pidfile.read_text())
        assert psutil.pid_exists(child)
        ld.stop()
        time.sleep(0.3)
        assert not psutil.pid_exists(child), "child survived stop()"
        assert not ld.is_running()


def test_prime95() -> None:
    with tempfile.TemporaryDirectory() as d:
        pt = Path(d) / "prime.txt"
        pt.write_text("WorkerThreads=4\nTortureMem=99\nStressTester=0\nTortureThreads=2\nCpuSupportsAVX512F=1\n")
        loads.update_prime_txt(pt, 36, 248, avx512=False, threads=0, torture_time_min=6)
        kv = dict(ln.split("=", 1) for ln in pt.read_text().splitlines())
        assert kv["WorkerThreads"] == "4"
        assert kv["StressTester"] == "1" and kv["UsePrimenet"] == "0"
        assert kv["MinTortureFFT"] == "36" and kv["MaxTortureFFT"] == "248"
        assert kv["TortureMem"] == "0" and kv["TortureTime"] == "6"
        assert kv["CpuSupportsAVX512F"] == "0"
        assert "TortureThreads" not in kv
        bak = Path(d) / "prime.txt.throttleid.bak"
        assert "TortureMem=99" in bak.read_text()
        loads.update_prime_txt(pt, 36, 248, avx512=True, threads=8)
        kv = dict(ln.split("=", 1) for ln in pt.read_text().splitlines())
        assert "CpuSupportsAVX512F" not in kv and kv["TortureCores"] == "8" and "TortureThreads" not in kv
        assert "TortureMem=99" in bak.read_text()  # backup only once

        # results.txt: only appended text is scanned
        exe = Path(d) / "prime95.exe"
        exe.write_bytes(b"")
        rs = Path(d) / "results.txt"
        rs.write_text("old FATAL ERROR: Rounding was 0.5\n")
        cfg = config.load_config(Path(d) / "none.json")
        ld = loads.make_load("prime95", cfg, exe=exe)
        ld._prepare()
        assert ld.result() == {"errors": []}
        with open(rs, "a") as fh:
            fh.write(
                "Self-test 36K passed!\nFATAL ERROR: Rounding was 0.5, expected less than 0.4\n"
                "Hardware failure detected\nPossible hardware errors have been detected\n"
            )
        errs = ld.result()["errors"]
        assert len(errs) == 3 and all("passed" not in e for e in errs), errs


def test_cinebench_parse() -> None:
    assert loads.parse_cinebench_score("CB 1234.56 (0.00)\n") == 1234.56
    assert loads.parse_cinebench_score("x\nCB 10.0 (1)\nCB  2050.5 (0.0)\n") == 2050.5
    assert loads.parse_cinebench_score("nothing") is None
    ld = loads.make_load("cinebench", config.DEFAULTS, exe="C:/a b/Cinebench.exe")
    cmd = ld._command()
    assert cmd.startswith('cmd /c start /b /wait "parentconsole" "C:/a b/Cinebench.exe"')
    assert "g_CinebenchMinimumTestDuration=600" in cmd and "g_CinebenchCpuXTest=true" in cmd
    with tempfile.TemporaryDirectory() as d:
        lg = Path(d) / "cb.log"
        lg.write_text("running\nCB 999.5 (0.00)\n")
        ld = loads.make_load("cinebench", config.DEFAULTS, exe="x", log_path=lg)
        assert ld.result()["score"] == 999.5
    fm = loads.make_load("furmark", config.DEFAULTS, exe="f.exe", duration_s=480)._command()
    assert fm[1:3] == ["--demo", "furmark-gl"] and fm[-2:] == ["--max-time", "480"]


def test_columns() -> None:
    f = ROOT / "files" / "17-11-2026_cinebench_10_min.CSV"
    with open(f, newline="", encoding="windows-1252") as fh:
        cols = [c for c in next(csv.reader(fh)) if c]
    res = preflight.check_columns(cols, ["idle", "cinebench", "prime95", "furmark"])
    print("  column checks:", [(c.name, c.status, c.detail[:70]) for c in res])
    assert not [c for c in res if c.status == "fail" and c.name.startswith("CPU")], res
    assert preflight.check_columns(["foo"], ["idle"])[0].status == "fail"
    assert preflight.check_columns(["foo"], []) == []
    gpu = preflight.check_columns(preflight.GPU_REQUIRED + ["Performance Limit - Power [Yes/No]"], ["furmark"])
    assert gpu[0].status == "warn"
    assert preflight.get_power_plan() != ""
    assert preflight.check_ac_power().status in ("ok", "fail")
    assert preflight.check_rtss(["idle", "furmark"]) is None  # only for game benchmarks
    orig = preflight.rtss_running
    try:
        preflight.rtss_running = lambda: False
        assert preflight.check_rtss(["game"]).status == "warn"
        preflight.rtss_running = lambda: True
        assert preflight.check_rtss(["game"]).status == "ok"
    finally:
        preflight.rtss_running = orig
    assert preflight.check_tool_paths(config.DEFAULTS, ["cinebench"])[0].status == "fail"


def test_autodetect() -> None:
    t = time.time()
    res = config.autodetect_tools()
    dt = time.time() - t
    assert set(res) == {"cinebench", "prime95", "furmark"}
    assert dt < 15, dt
    print(f"  autodetect {dt:.1f}s ->", res)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PASSED")
