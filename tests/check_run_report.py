"""Smoke check: live_app serves /run/2, /run/1 and a not-found /run/999 from a COPY of data/.

    ./venv/Scripts/python.exe tests/check_run_report.py
"""
from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    import os
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        shutil.copytree(ROOT / "data", tmp / "data")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = dict(os.environ, THROTTLEID_PORT=str(port), THROTTLEID_DATA_DIR=str(tmp / "data"))
        out = open(tmp / "app.log", "wb")
        proc = subprocess.Popen([sys.executable, str(ROOT / "live_app.py")], cwd=ROOT, env=env,
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 40
            for path in ("/run/2", "/run/1", "/run/999"):
                while True:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
                            assert r.status == 200, (path, r.status)
                            break
                    except Exception:
                        assert proc.poll() is None, "live_app exited early"
                        assert time.time() < deadline, f"timeout waiting for {path}"
                        time.sleep(0.5)
            time.sleep(2)
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
            out.close()
        log = (tmp / "app.log").read_text(errors="replace")
        assert "Traceback" not in log, log[-2000:]
    print("run report pages ok")


if __name__ == "__main__":
    main()
