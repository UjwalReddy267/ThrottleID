"""Plain-assert checks of throttleid.livefeed and a smoke run of live_app.py.
Run: venv/Scripts/python.exe tests/check_livefeed.py
"""
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import csvlog, storage  # noqa: E402
from throttleid.hwinfo_sm import unique_columns  # noqa: E402
from throttleid.livefeed import CsvTail, HwinfoMonitor, active_session, session_status  # noqa: E402
from throttleid.sim import SharedMemorySimulator, load_log, split_column  # noqa: E402

CSV = ROOT / "files" / "cinebench_30_min.CSV"
N = 70


def close(a: np.ndarray, b: np.ndarray) -> bool:
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (np.abs(a - b) <= 1e-3 + 1e-6 * np.abs(b))))


def sample_log():
    raw_cols, sensors, data = load_log(CSV)
    units = [split_column(c)[1] for c in raw_cols]
    return raw_cols, sensors, units, data[:N]


def check_csvtail(tmp: Path) -> None:
    cols, sensors, units, data = sample_log()
    names = unique_columns(cols)
    t0 = datetime(2026, 3, 9, 9, 5, 58, 191000)  # unpadded date/time like HWiNFO, crosses a minute
    path = tmp / "grow.csv"
    tail = CsvTail(path)
    assert len(tail.poll()) == 0 and len(tail.frame) == 0  # file does not exist yet
    w = csvlog.HWiNFOCsvWriter(path, cols, units, sensors)
    assert len(tail.poll()) == 0  # header only
    sent = 0
    for chunk in (7, 1, 22, 15, N - 45):
        for i in range(sent, sent + chunk):
            w.write(t0 + timedelta(seconds=i), list(data[i]))
        sent += chunk
        new = tail.poll()
        assert len(new) == chunk, (len(new), chunk)
        assert len(tail.frame) == sent
        assert len(tail.poll()) == 0  # nothing new -> nothing returned
    assert list(tail.frame.columns) == names + ["t_s"]
    assert close(tail.frame[names].to_numpy(), data), "values differ from the source log"
    assert np.allclose(tail.frame["t_s"].to_numpy(), np.arange(N))
    w.close()  # footer: header repeated + ',,' sensor row
    assert len(tail.poll()) == 0 and len(tail.frame) == N, "footer must be ignored"
    # the standard loader agrees with the tail (2 footer rows are not data)
    ref = csvlog.load_hwinfo_csv(path)
    assert len(ref) == N and np.allclose(ref["t_s"].to_numpy(), tail.frame["t_s"].to_numpy())


def check_partial_lines(tmp: Path) -> None:
    cols, sensors, units, data = sample_log()
    src = tmp / "full.csv"
    with csvlog.HWiNFOCsvWriter(src, cols, units, sensors) as w:
        t0 = datetime(2026, 3, 9, 23, 59, 50)
        for i in range(30):  # crosses midnight
            w.write(t0 + timedelta(seconds=i), list(data[i]))
    raw = src.read_bytes()
    dst = tmp / "bytes.csv"
    dst.write_bytes(b"")
    tail = CsvTail(dst)
    pos, step, last = 0, 997, 0
    while pos < len(raw):
        nxt = min(pos + step, len(raw))
        with open(dst, "ab") as fh:
            fh.write(raw[pos:nxt])
        pos = nxt
        tail.poll()
        complete = raw[:pos].count(b"\n")  # header + rows (+ footer once written)
        assert len(tail.frame) <= max(complete - 1, 0), "consumed a partial line"
        assert len(tail.frame) >= last
        last = len(tail.frame)
    assert len(tail.frame) == 30
    assert tail.frame["t_s"].iloc[-1] == 29.0
    assert close(tail.frame[unique_columns(cols)].to_numpy(), data[:30])
    capped = CsvTail(dst, max_rows=10)
    capped.poll()
    assert len(capped.frame) == 10 and capped.dropped == 20
    assert capped.frame["t_s"].iloc[0] == 20.0
    # a half-written row is not consumed until its newline arrives
    half = tmp / "half.csv"
    lines = raw.splitlines(keepends=True)
    half.write_bytes(b"".join(lines[:3]) + lines[3][:40])
    t = CsvTail(half)
    t.poll()
    assert len(t.frame) == 2
    with open(half, "ab") as fh:
        fh.write(lines[3][40:])
    t.poll()
    assert len(t.frame) == 3


def check_monitor() -> None:
    mapping = r"Local\ThrottleID_LIVEFEED_TEST"
    raw_cols, _s, data = load_log(CSV)
    mon = HwinfoMonitor(mapping)
    assert len(mon.poll()) == 0 and not mon.available and mon.error  # mapping absent
    with SharedMemorySimulator(CSV, mapping, speed=5.0) as sim:
        sim.start(loop=True)
        mon = HwinfoMonitor(mapping)
        deadline = time.time() + 6
        got = 0
        while time.time() < deadline and got < 3:
            got += len(mon.poll())
            time.sleep(0.3)
        assert mon.available and got >= 3, got
        fr = mon.frame
        assert len(fr) == got and fr["t_s"].is_monotonic_increasing and fr["t_s"].iloc[0] == 0.0
        assert list(fr.columns[: len(raw_cols)]) == unique_columns(raw_cols)
        assert len(mon.poll()) <= 1  # at most one row per poll
        row = fr.iloc[0, : len(raw_cols)].to_numpy(dtype=float)
        assert any(close(row, data[i]) for i in range(len(data))), "monitor row is not a simulated row"
    mon.close()


def check_session_helpers(tmp: Path) -> None:
    conn = storage.connect(tmp / "t.db")
    assert active_session(conn) is None
    a = storage.create_session(conn, "Balanced", 22.0, True)
    b = storage.create_session(conn, "Balanced", 22.0, True)
    assert active_session(conn)["id"] == b
    storage.finish_session(conn, b, "done")
    assert active_session(conn)["id"] == a
    run_dir = tmp / "runs" / str(a)
    assert session_status(run_dir) is None
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({"updated_at": "2000-01-01T00:00:00"}))
    assert session_status(run_dir)["updated_at"].startswith("2000")
    assert active_session(conn, tmp) is None, "stale runner must be ignored"
    (run_dir / "status.json").write_text(json.dumps({"updated_at": datetime.now().isoformat(timespec="seconds")}))
    assert active_session(conn, tmp)["id"] == a
    (run_dir / "status.json").write_text("{broken")
    assert session_status(run_dir) is None
    # unreadable status.json (e.g. read collided with the runner's atomic replace) must not end a live
    # session: judged by the file's mtime instead
    assert active_session(conn, tmp)["id"] == a, "fresh but unreadable status.json -> still running"
    old = time.time() - 600
    os.utime(run_dir / "status.json", (old, old))
    assert active_session(conn, tmp) is None, "unreadable and old -> stale"
    conn.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_live_app(tmp: Path) -> None:
    port = free_port()
    env = dict(os.environ, THROTTLEID_PORT=str(port), THROTTLEID_DATA_DIR=str(tmp / "appdata"))
    out = open(tmp / "app.log", "wb")
    proc = subprocess.Popen([sys.executable, str(ROOT / "live_app.py")], cwd=ROOT, env=env,
                            stdout=out, stderr=subprocess.STDOUT)
    try:
        codes: dict[str, int] = {}
        deadline = time.time() + 40
        for path in ("/", "/setup", "/history"):
            while True:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
                        codes[path] = r.status
                        break
                except Exception:
                    assert proc.poll() is None, "live_app exited early"
                    assert time.time() < deadline, f"timeout waiting for {path}"
                    time.sleep(0.5)
        assert codes == {"/": 200, "/setup": 200, "/history": 200}, codes
        time.sleep(2.5)  # let a few feed ticks run
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        out.close()
    log = (tmp / "app.log").read_text(errors="replace")
    assert "Traceback" not in log, log[-2000:]


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        check_csvtail(tmp)
        print("csvtail ok")
        check_partial_lines(tmp)
        print("partial lines ok")
        check_monitor()
        print("monitor ok")
        check_session_helpers(tmp)
        print("session helpers ok")
        check_live_app(tmp)
        print("live_app smoke ok")
    print("all livefeed checks passed")


if __name__ == "__main__":
    main()
