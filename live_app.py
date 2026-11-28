"""ThrottleID live dashboard (NiceGUI).

    venv\\Scripts\\python.exe live_app.py        ->  http://localhost:8080

Env: THROTTLEID_PORT (default 8080), THROTTLEID_DATA_DIR (default ./data), THROTTLEID_HOST (default
127.0.0.1). The dashboard has no login and can launch the configured stress-tool executables, so it
listens on this machine only; binding it to a LAN address lets anyone on that network run programs.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nicegui import app, ui  # noqa: E402

from throttleid.ui.common import DATA_DIR, get_conn  # noqa: E402
from throttleid.ui.compare import compare_page  # noqa: E402
from throttleid.ui.dashboard import dashboard_page  # noqa: E402
from throttleid.ui.feed import Feed  # noqa: E402
from throttleid.ui.history import history_page  # noqa: E402
from throttleid.ui.run_report import run_report_page  # noqa: E402
from throttleid.ui.setup import setup_page  # noqa: E402

feed = Feed(get_conn(), DATA_DIR)
app.timer(1.0, feed.tick)  # one shared 1 Hz data tick for all browser clients


@ui.page("/")
def index() -> None:
    dashboard_page(feed)


@ui.page("/setup")
def setup() -> None:
    setup_page(feed)


@ui.page("/history")
def history(session: int | None = None) -> None:
    history_page(session)


@ui.page("/run/{session_id}")
async def run_report(session_id: int) -> None:
    await run_report_page(session_id)


@ui.page("/compare/{id_a}/{id_b}")
async def compare_runs(id_a: int, id_b: int) -> None:
    await compare_page(id_a, id_b)


if __name__ in {"__main__", "__mp_main__"}:
    logging.basicConfig(level=logging.INFO)
    ui.run(host=os.environ.get("THROTTLEID_HOST", "127.0.0.1"),  # NiceGUI's default would be 0.0.0.0
           port=int(os.environ.get("THROTTLEID_PORT", "8080")), title="ThrottleID Live",
           reload=False, show=False, dark=True)
