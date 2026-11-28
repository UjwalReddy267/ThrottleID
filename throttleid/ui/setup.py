"""Setup page ('/setup'): tool paths, test plan, pre-flight, start."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from nicegui import run, ui

from throttleid import config as cfgmod
from throttleid import preflight, storage
from throttleid.hwinfo_sm import HWiNFOReader

from .common import ALL_TESTS, CONFIG_PATH, DATA_DIR, ROOT, get_conn, load_cfg, page_frame
from .feed import Feed

TOOLS = ["cinebench", "prime95", "furmark"]
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
TOOL_LABELS = {"cinebench": "Cinebench", "prime95": "Prime95", "furmark": "FurMark"}
ICONS = {"ok": "✅", "warn": "⚠️", "fail": "❌"}
DEFAULT_SAMPLE = "cinebench_30_min.CSV"


def pick_exe(title: str, current: str = "") -> str:
    """Open a native file dialog (blocking; call via run.io_bound). Returns '' if cancelled."""
    import tkinter as tk
    from tkinter import filedialog

    start = Path(current).parent if current and Path(current).parent.is_dir() else Path.home()
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # otherwise the dialog can open behind the browser
    try:
        path = filedialog.askopenfilename(parent=root, title=title, initialdir=str(start),
                                          filetypes=[("Programs", "*.exe"), ("All files", "*.*")])
    finally:
        root.destroy()
    return str(Path(path)) if path else ""


def sample_csvs() -> list[str]:
    return sorted({p.name for p in (ROOT / "files").glob("*.CSV")})


def sample_columns(name: str) -> list[str]:
    with open(ROOT / "files" / name, encoding="windows-1252", newline="") as fh:
        header = next(csv.reader(fh))
    return [c for c in header[2:] if c]


def sim_checks(sample: str, tests: list[str]) -> list[preflight.Check]:
    out = [preflight.check_ac_power(), preflight.check_power_plan(),
           preflight.Check("HWiNFO shared memory", "ok", "simulated")]
    out.extend(preflight.check_columns(sample_columns(sample), tests))
    return out


def spawn_session(sid: int, tests: list[str], sim_csv: str | None, time_scale: float,
                  games: bool = True) -> None:
    """Start the runner process detached from this server (same as the old Streamlit page).
    ``games=False`` ends the session after the suite instead of offering game benchmarks."""
    run_dir = DATA_DIR / "runs" / str(sid)
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "throttleid.session", "--session-id", str(sid),
           "--tests", ",".join(tests), "--data-dir", str(DATA_DIR), "--config", str(CONFIG_PATH)]
    if not games:
        cmd.append("--no-await")
    if sim_csv:
        cmd += ["--simulate", str(ROOT / "files" / sim_csv), "--time-scale", str(time_scale)]
    # Launch through a short-lived intermediate process that starts the runner and exits at once.
    # The runner is then orphaned (its parent is gone), so stopping or restarting the dashboard -
    # even with a process-tree kill (taskkill /T, IDE/preview stop) - never kills a running test.
    # It also tries to break away from the server's Windows job object, if one allows it.
    out = run_dir / "session.out"
    subprocess.run([sys.executable, "-c", _LAUNCHER, str(out), *cmd], cwd=ROOT, check=True,
                   stdin=subprocess.DEVNULL, timeout=30,
                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)


_LAUNCHER = f"""
import subprocess, sys
out, cmd = sys.argv[1], sys.argv[2:]
base = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
with open(out, "wb") as fh:
    for flags in (base | {CREATE_BREAKAWAY_FROM_JOB}, base):
        try:
            subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=flags, close_fds=True)
            break
        except OSError:
            if flags == base:
                raise
"""


class SetupPage:
    def __init__(self, feed: Feed) -> None:
        self.feed = feed
        self.cfg = load_cfg()
        self.tool_inputs: dict[str, ui.input] = {}
        self.test_boxes: dict[str, ui.checkbox] = {}
        self.checks: list[preflight.Check] | None = None

    # ------------------------------------------------------------ helpers
    def selected_tests(self) -> list[str]:
        return [t for t in ALL_TESTS if self.test_boxes[t].value]

    def games_on(self) -> bool:
        return bool(self.games_box.value)

    def preflight_tests(self) -> list[str]:
        """Selected suite tests plus "game" (pre-flight then checks CPU and GPU readings)."""
        return self.selected_tests() + (["game"] if self.games_on() else [])

    def current_cfg(self) -> dict:
        for k in TOOLS:
            self.cfg["tools"][k] = (self.tool_inputs[k].value or "").strip()
        self.cfg["ambient_c"] = float(self.ambient.value if self.ambient.value is not None else 22.0)
        self.cfg["games"] = self.games_on()
        return self.cfg

    def sim_on(self) -> bool:
        return bool(self.sim_switch.value)

    # ------------------------------------------------------------ build
    def build(self) -> None:
        with ui.card().classes("w-full max-w-3xl"):
            ui.label("Tool locations").classes("text-h6")
            for k in TOOLS:
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    self.tool_inputs[k] = ui.input(f"{TOOL_LABELS[k]} executable",
                                                   value=self.cfg["tools"].get(k, "")).classes("grow")
                    ui.button("Browse", icon="folder_open",
                              on_click=lambda _e, k=k: self.browse(k)).props("outline dense")
            with ui.row():
                ui.button("Auto-detect", icon="search", on_click=self.autodetect).props("outline")
                self.detect_label = ui.label("").classes("text-caption self-center")
        with ui.card().classes("w-full max-w-3xl"):
            ui.label("Test plan").classes("text-h6")
            with ui.row():
                for t in ALL_TESTS:
                    self.test_boxes[t] = ui.checkbox(t, value=True, on_change=self.invalidate)
                self.games_box = ui.checkbox("game benchmarks", value=bool(self.cfg.get("games", True)),
                                             on_change=self.invalidate)
            ui.label("Game benchmarks (manual, optional) are offered after the other tests; "
                     "untick it to end the session when they finish.").classes(
                "text-caption opacity-70")
            self.ambient = ui.number("Ambient temperature (°C)", value=float(self.cfg.get("ambient_c", 22.0)),
                                     min=0, max=50, step=0.5, format="%.1f").classes("w-64")
            self.sim_switch = ui.switch("Simulation mode (replay a sample CSV, dummy loads)",
                                        on_change=self.invalidate)
            self.sim_box = ui.row().classes("items-center gap-4")
            with self.sim_box:
                samples = sample_csvs()
                self.sim_csv = ui.select(samples, value=DEFAULT_SAMPLE if DEFAULT_SAMPLE in samples else
                                         (samples[0] if samples else None), label="Sample CSV").classes("w-72")
                self.time_scale = ui.slider(min=1, max=50, value=20).props("label-always").classes("w-64")
                ui.label("time scale")
            self.sim_box.bind_visibility_from(self.sim_switch, "value")
        with ui.card().classes("w-full max-w-3xl"):
            with ui.row().classes("items-center gap-3"):
                ui.button("Save settings", icon="save", on_click=self.save).props("outline")
                self.pf_btn = ui.button("Run pre-flight", icon="fact_check", on_click=self.run_preflight)
                self.start_btn = ui.button("Start test", icon="play_arrow", color="positive",
                                           on_click=self.start)
                self.spinner = ui.spinner(size="sm")
                self.spinner.set_visibility(False)
            self.results = ui.column().classes("gap-1")
            self.hint = ui.label("").classes("text-caption opacity-70")
        self.refresh_start()
        ui.timer(2.0, self.refresh_start)

    # ------------------------------------------------------------ actions
    def invalidate(self, _e=None) -> None:
        self.checks = None
        self.results.clear()
        self.refresh_start()

    async def browse(self, kind: str) -> None:
        """Native Windows file picker; the server runs on the same machine as the browser."""
        current = (self.tool_inputs[kind].value or "").strip()
        path = await run.io_bound(pick_exe, f"Select the {TOOL_LABELS[kind]} executable", current)
        if path:
            self.tool_inputs[kind].set_value(path)
            self.invalidate()

    async def autodetect(self) -> None:
        self.detect_label.set_text("searching...")
        try:
            found = await run.io_bound(cfgmod.autodetect_tools)
        except Exception as exc:  # scanning must never break the page
            self.detect_label.set_text(f"auto-detect problem: {exc}")
            return
        n = 0
        for k in TOOLS:
            if found.get(k) and not self.tool_inputs[k].value:
                self.tool_inputs[k].set_value(found[k])
                n += 1
        self.detect_label.set_text(f"filled {n} empty path(s)")

    def save(self) -> None:
        cfgmod.save_config(self.current_cfg(), CONFIG_PATH)
        ui.notify("Settings saved", type="positive")

    async def run_preflight(self) -> None:
        tests = self.preflight_tests()
        cfg = self.current_cfg()
        self.pf_btn.disable()
        self.spinner.set_visibility(True)
        try:
            if self.sim_on():
                self.checks = await run.io_bound(sim_checks, self.sim_csv.value, tests)
            else:
                self.checks = await run.io_bound(preflight.run_preflight, cfg, tests, HWiNFOReader)
        except Exception as exc:
            self.checks = [preflight.Check("Pre-flight", "fail", f"{type(exc).__name__}: {exc}")]
        finally:
            self.pf_btn.enable()
            self.spinner.set_visibility(False)
        self.results.clear()
        with self.results:
            for c in self.checks:
                ui.label(f"{ICONS.get(c.status, '')} {c.name} - {c.detail}")
        self.refresh_start()

    def refresh_start(self) -> None:
        running = self.feed.session_id is not None
        failed = any(c.status == "fail" for c in self.checks or [])
        sim = self.sim_on()
        need_pf = not sim and (self.checks is None or failed)
        nothing = not self.preflight_tests()
        blocked = running or nothing or need_pf
        self.start_btn.set_enabled(not blocked)
        if running:
            self.hint.set_text(f"Session #{self.feed.session_id} is running; abort it on the dashboard first.")
        elif nothing:
            self.hint.set_text("Select at least one test.")
        elif need_pf:
            self.hint.set_text("Run pre-flight with no failures to enable Start.")
        elif not self.selected_tests():
            self.hint.set_text("Only game benchmarks selected: the session goes straight to them.")
        else:
            self.hint.set_text("")

    async def start(self) -> None:
        tests = self.selected_tests()
        cfg = self.current_cfg()
        sim = self.sim_on()
        cfgmod.save_config(cfg, CONFIG_PATH)
        ac = next((c.status == "ok" for c in self.checks or [] if c.name == "AC power"), None)
        plan_name = await run.io_bound(preflight.get_power_plan)
        sid = storage.create_session(get_conn(), plan_name, cfg["ambient_c"], ac,
                                     notes="tests=" + ",".join(self.preflight_tests()))
        spawn_session(sid, tests, self.sim_csv.value if sim else None, float(self.time_scale.value),
                      games=self.games_on())
        ui.notify(f"Session #{sid} started", type="positive")
        ui.navigate.to("/")


def setup_page(feed: Feed) -> None:
    with page_frame("Setup", "/setup"):
        SetupPage(feed).build()
