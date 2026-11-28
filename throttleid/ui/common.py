"""Shared UI helpers: paths, DB connection, formatting, page chrome."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from nicegui import ui

from throttleid import config as cfgmod
from throttleid import storage

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("THROTTLEID_DATA_DIR") or storage.DATA_DIR)
DB_PATH = DATA_DIR / "throttleid.db"
CONFIG_PATH = DATA_DIR / "config.json"
ALL_TESTS = ["idle", "cinebench", "prime95", "furmark"]

_conn = None


def get_conn():
    """One shared SQLite connection (used only from the event loop)."""
    global _conn
    if _conn is None:
        _conn = storage.connect(DB_PATH)
    return _conn


def running_session_id() -> int | None:
    """Id of the session whose runner is alive (stale 'running' rows from a crash don't count)."""
    from throttleid.livefeed import active_session
    sess = active_session(get_conn(), DATA_DIR)
    return int(sess["id"]) if sess else None


def confirm_delete(ids: list[int], on_deleted) -> None:
    """Ask, then permanently delete the sessions (DB rows + runs/<id> folders); a running one is refused."""
    ids = sorted({int(i) for i in ids})
    if not ids:
        return
    running = running_session_id()
    if running in ids:
        ui.notify(f"Session #{running} is running; abort it on the dashboard before deleting it.",
                  type="warning")
        return
    what = f"session #{ids[0]}" if len(ids) == 1 else f"{len(ids)} sessions ({', '.join(f'#{i}' for i in ids)})"
    with ui.dialog() as dlg, ui.card():
        ui.label(f"Delete {what}?").classes("text-h6")
        ui.label("This permanently removes their tests, results and recorded CSV files. "
                 "It cannot be undone.").classes("opacity-80")

        def do_delete() -> None:
            for i in ids:
                storage.delete_session(get_conn(), i, DATA_DIR)
            dlg.close()
            ui.notify(f"Deleted {what}", type="positive")
            on_deleted()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dlg.close).props("flat")
            ui.button("Delete", icon="delete", color="negative", on_click=do_delete)
    dlg.open()


def load_cfg() -> dict:
    return cfgmod.load_config(CONFIG_PATH)


def fmt_value(value, unit: str | None = "") -> str:
    """Human-readable metric value; seconds become m:ss."""
    if value is None or value != value:
        return "-"
    if unit == "s":
        return f"{int(value) // 60}:{int(value) % 60:02d}"
    return f"{value:,.1f} {unit or ''}".strip()


def fmt_mmss(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


NAV = [("Dashboard", "/", "monitor_heart"), ("Setup", "/setup", "tune"), ("History", "/history", "history")]

CSS = """
.tid-throttle { box-shadow: 0 0 0 2px rgba(239,68,68,.6); }  /* static emphasis, no flashing */
.tid-card-ok { background: #14532d !important; color: #dcfce7 !important; }
.tid-card-limited { background: #92400e !important; color: #fef3c7 !important; }
.tid-card-throttle { background: #b91c1c !important; color: #fff !important; }
.tid-step { padding: 2px 10px; border-radius: 14px; border: 1px solid rgba(148,163,184,.5); font-size: .85rem; }
.tid-step-done { background: rgba(34,197,94,.18); border-color: #22c55e; }
.tid-step-running { background: #2563eb; color: #fff; border-color: #60a5fa; font-weight: 600; }
.tid-step-failed { background: rgba(239,68,68,.25); border-color: #ef4444; }
.tid-step-aborted { background: rgba(245,158,11,.25); border-color: #f59e0b; }
.tid-step-pending { opacity: .6; }
.tid-tile { min-width: 150px; }
"""


@contextmanager
def page_frame(title: str, active: str):
    """Header with navigation + dark toggle, then a centered content column."""
    ui.add_css(CSS)
    dark = ui.dark_mode(True)
    ui.page_title(f"ThrottleID Live - {title}")
    with ui.header().classes("items-center gap-4 px-4 py-2"):
        ui.label("ThrottleID Live").classes("text-lg font-bold")
        for label, href, icon in NAV:
            btn = ui.button(label, icon=icon, on_click=lambda h=href: ui.navigate.to(h))
            btn.props("flat color=white" + (" no-caps" if True else ""))
            if href == active:
                btn.props("outline")
        ui.space()
        ui.icon("dark_mode")
        ui.switch(value=True, on_change=lambda e: dark.set_value(e.value)).props("color=white dense")
    with ui.column().classes("w-full max-w-[1800px] mx-auto gap-3 p-3") as col:
        yield col
