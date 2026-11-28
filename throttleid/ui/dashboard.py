"""The live dashboard page ('/')."""
from __future__ import annotations

import logging

import pandas as pd
from nicegui import ui

from throttleid import metrics, storage

from . import charts
from .common import fmt_mmss, fmt_value, get_conn, page_frame
from .feed import Feed

log = logging.getLogger("throttleid.live")

KIND_LABEL = {"idle": "Idle", "cinebench": "Cinebench", "prime95": "Prime95", "furmark": "FurMark",
              "cooldown": "Cooldown", "game": "Game", "awaiting": "Awaiting choice"}
GAME_TEXT = {
    "waiting_for_game": "Launch {game} now (keep RTSS running for FPS). Detection starts when the GPU gets busy.",
    "in_game": "Game detected. Start the in-game benchmark \u2014 it is detected automatically when load steps up.",
    "benchmark": "Benchmark running.",
}
STEP_ICON = {"done": "check_circle", "failed": "cancel", "aborted": "stop_circle",
             "running": "play_circle", "pending": "radio_button_unchecked"}
STATE_TEXT = {"ok": "OK", "limited": "LIMITED", "throttle": "THROTTLING"}
MODE_CHIP = {
    "session": ("primary", "play_circle"), "monitor": ("teal", "visibility"),
    "unavailable": ("negative", "error"),
}
CPU_TILES = [("sustained_power_w", "Sustained power"), ("watts_at_tjmax_w", "Watts at TjMax"),
             ("sustained_clock_mhz", "Sustained clock"), ("time_to_thermal_limit_s", "Time to thermal limit"),
             ("time_to_stapm_s", "Time to STAPM")]
GPU_TILES = [("gpu_sustained_power_w", "GPU sustained power"), ("gpu_temp_max_c", "GPU temp max"),
             ("gpu_hotspot_max_c", "GPU hot spot max"), ("gpu_mem_junction_max_c", "GPU mem junction max")]


CPU_LIMIT_LABELS = {"thermal": "Thermal", "stapm": "STAPM", "ppt_fast": "PPT FAST", "ppt_slow": "PPT SLOW",
                    "tdc": "TDC", "edc": "EDC"}


def _last(df: pd.DataFrame, col: str | None) -> float | None:
    if not col or col not in df.columns or not len(df):
        return None
    v = pd.to_numeric(df[col].iloc[-1:], errors="coerce").iloc[0]
    return None if pd.isna(v) else float(v)


def cpu_limits_text(df: pd.DataFrame, m: dict) -> str:
    """'Thermal 100% / 95%' = current HWiNFO reading / share of loaded time spent at the limit."""
    parts = []
    for key, label in CPU_LIMIT_LABELS.items():
        now = _last(df, metrics.find_col(df, metrics.LIMITERS[key]))
        share = m.get(f"limiter_share_{key}_pct", (None, ""))[0]
        if now is None and share is None:
            continue
        parts.append(f"{label} {'-' if now is None else f'{now:.0f}%'} / {'-' if share is None else f'{share:.0f}%'}")
    return "  ·  ".join(parts) or "-"


def gpu_limits_text(df: pd.DataFrame, m: dict) -> str:
    """'Power Yes / 45%' = current flag / share of loaded time the flag was set."""
    parts = []
    for col in df.columns:
        mt = metrics.GPU_LIMIT_RE.match(str(col))
        if not mt:
            continue
        name = mt.group(1)
        now = _last(df, col)
        share = m.get(f"gpu_limit_share_{metrics._slug(name)}_pct", (None, ""))[0]
        parts.append(f"{name} {'-' if now is None else ('Yes' if now > 0.5 else 'No')} / "
                     f"{'-' if share is None else f'{share:.0f}%'}")
    return "  ·  ".join(parts) or "-"


class Dashboard:
    def __init__(self, feed: Feed) -> None:
        self.feed = feed
        self.seen_epoch = -1
        self.seen_version = -1
        self.seen_finished = feed.finished["seq"] if feed.finished else 0
        self.sig: dict[str, object] = {}
        self.tiles: dict[str, ui.label] = {}
        self.cpu_opts = charts.cpu_options()
        self.gpu_opts = charts.gpu_options()
        self.alert_holders: dict[str, ui.column] = {}
        self.gpu_chart_key: tuple | None = None

    # ------------------------------------------------------------ build
    def build(self) -> None:
        f = self.feed
        self.banner = ui.card().classes("w-full bg-blue-900 text-white")
        self.banner.set_visibility(False)
        self._build_awaiting()
        self._build_status()
        self._build_game()
        with ui.row().classes("w-full gap-3 no-wrap items-stretch"):
            for dom in ("cpu", "gpu"):
                self.alert_holders[dom] = ui.column().classes("w-1/2")
        with ui.row().classes("w-full gap-3 no-wrap"):
            with ui.card().classes("w-1/2 p-2"):
                ui.label("CPU").classes("text-subtitle1 font-bold")
                self.cpu_chart = ui.echart(self.cpu_opts).classes("w-full").style(f"height: {charts.CHART_HEIGHT}px")
                self.cpu_opts = self.cpu_chart.options
            with ui.card().classes("w-1/2 p-2"):
                ui.label("GPU").classes("text-subtitle1 font-bold")
                self.gpu_holder = ui.column().classes("w-full")
                self._make_gpu_chart(False)
        self._build_tiles()
        with ui.card().classes("w-full"):
            ui.label("Event log").classes("text-subtitle1 font-bold")
            self.event_table = ui.table(
                columns=[{"name": "t", "label": "t (s)", "field": "t_s", "align": "left"},
                         {"name": "kind", "label": "Event", "field": "kind", "align": "left"},
                         {"name": "msg", "label": "Details", "field": "message", "align": "left"}],
                rows=[], row_key="n", pagination={"rowsPerPage": 8, "descending": True, "sortBy": "n"},
            ).classes("w-full").props("dense flat")
        if f.finished:
            self._show_finished(f.finished, notify=False)
        self.refresh()
        ui.timer(1.0, self.refresh)

    def _make_gpu_chart(self, fps: bool) -> None:
        self.gpu_chart_key = (fps,)
        self.gpu_series = charts.GPU_GAME_SERIES if fps else charts.GPU_SERIES
        opts = charts.gpu_game_options() if fps else charts.gpu_options()
        self.gpu_holder.clear()
        with self.gpu_holder:
            self.gpu_chart = ui.echart(opts).classes("w-full").style(
                f"height: {charts.GAME_CHART_HEIGHT if fps else charts.CHART_HEIGHT}px")
        self.gpu_opts = self.gpu_chart.options

    def _build_awaiting(self) -> None:
        self.await_card = ui.card().classes("w-full bg-blue-900 text-white")
        with self.await_card:
            with ui.row().classes("items-center gap-3"):
                ui.icon("sports_esports", size="md")
                ui.label("Suite finished. Run a game benchmark or finish the session.").classes(
                    "text-h6 font-bold")
            with ui.row().classes("items-center gap-3"):
                self.game_input = ui.input("Game name").props("dark outlined dense").classes("w-72")
                ui.button("Run game benchmark", icon="play_arrow", color="positive",
                          on_click=lambda: self._send("game", (self.game_input.value or "").strip() or None)
                          ).props("no-caps")
                ui.button("Finish session", icon="flag", color="white",
                          on_click=lambda: self._send("finish")).props("no-caps text-color=primary")
            self.await_countdown = ui.label("").classes("opacity-90")
        self.await_card.set_visibility(False)

    def _build_game(self) -> None:
        self.game_card = ui.card().classes("w-full")
        with self.game_card:
            with ui.row().classes("items-center gap-3 w-full"):
                ui.icon("sports_esports", size="md")
                self.game_title = ui.label("").classes("text-h6 font-bold")
            self.game_text = ui.label("").classes("text-subtitle1")
            self.bench_banner = ui.label("").classes(
                "text-h6 font-bold text-white bg-blue-700 rounded px-3 py-1")
            with ui.row().classes("items-center gap-3"):
                ui.button("Benchmark started now", icon="timer", on_click=lambda: self._send("mark_start")
                          ).props("outline no-caps")
                ui.button("Benchmark ended now", icon="timer_off", on_click=lambda: self._send("mark_end")
                          ).props("outline no-caps")
                ui.button("Done with this game", icon="done_all", color="primary",
                          on_click=lambda: self._send("end_game")).props("no-caps")
            self.seg_holder = ui.column().classes("gap-0")
        self.game_card.set_visibility(False)

    def _send(self, cmd: str, arg: str | None = None) -> None:
        sid = self.feed.session_id
        send = getattr(storage, "send_command", None)
        if sid is None or send is None:
            ui.notify("Cannot send command (no running session)", type="negative")
            return
        try:
            send(get_conn(), sid, cmd, arg)
        except Exception as exc:
            log.exception("send_command failed")
            ui.notify(f"Command failed: {exc}", type="negative")
            return
        ui.notify({"game": "Starting game benchmark...", "finish": "Finishing session...",
                   "mark_start": "Benchmark start marked", "mark_end": "Benchmark end marked",
                   "end_game": "Ending this game test..."}.get(cmd, cmd), type="info")

    def _build_status(self) -> None:
        with ui.card().classes("w-full"):
            with ui.row().classes("items-center gap-3 w-full"):
                self.mode_chip = ui.chip("", icon="visibility", color="teal").props("dense square")
                self.mode_note = ui.label("").classes("text-caption opacity-70")
                ui.space()
                self.abort_btn = ui.button("Abort session", icon="stop", color="negative",
                                           on_click=self._confirm_abort).props("dense")
            self.timeline = ui.row().classes("items-center gap-2")
            with ui.row().classes("items-center gap-3 w-full no-wrap"):
                self.progress = ui.linear_progress(value=0, show_value=False).classes("grow")
                self.progress_text = ui.label("").classes("text-caption")

    def _build_tiles(self) -> None:
        for title, defs, key in (("CPU", CPU_TILES, "cpu"), ("GPU", GPU_TILES, "gpu")):
            with ui.row().classes("w-full gap-3 items-stretch"):
                for k, label in defs:
                    with ui.card().classes("tid-tile p-3"):
                        ui.label(label).classes("text-caption opacity-70")
                        self.tiles[k] = ui.label("-").classes("text-h6")
                with ui.card().classes("tid-tile p-3 grow"):
                    ui.label(f"{title} limits — now / % of load time at limit").classes("text-caption opacity-70")
                    self.tiles[f"{key}_shares"] = ui.label("-").classes("text-subtitle1")

    # ------------------------------------------------------------ actions
    def _confirm_abort(self) -> None:
        sid = self.feed.session_id
        if sid is None:
            return

        def do_abort(dlg) -> None:
            storage.request_abort(get_conn(), sid)
            ui.notify("Abort requested", type="warning")
            dlg.close()

        with ui.dialog() as dlg, ui.card():
            ui.label(f"Abort session #{sid}? Running loads are stopped and the session ends.")
            with ui.row():
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("Abort", color="negative", on_click=lambda: do_abort(dlg))
        dlg.open()

    def _show_finished(self, fin: dict, notify: bool = True) -> None:
        self.banner.clear()
        with self.banner:
            with ui.row().classes("items-center gap-3"):
                ui.icon("flag", size="sm")
                ui.label(f"Session #{fin['id']} finished: {fin['status']}")
                ui.link("Open in History", f"/history?session={fin['id']}").classes("text-white underline")
                ui.button(icon="close", on_click=lambda: self.banner.set_visibility(False)).props(
                    "flat dense round color=white")
        self.banner.set_visibility(True)
        if notify:
            ui.notify(f"Session #{fin['id']} finished: {fin['status']}",
                      type="positive" if fin["status"] == "done" else "warning", close_button=True)

    # ------------------------------------------------------------ refresh
    def refresh(self) -> None:
        f = self.feed
        try:
            self._refresh_header()
            self._refresh_awaiting()
            self._refresh_game()
            self._refresh_alerts()
            self._refresh_charts()
            self._refresh_tiles()
            self._refresh_events()
            if f.finished and f.finished["seq"] > self.seen_finished:
                self.seen_finished = f.finished["seq"]
                self._show_finished(f.finished)
        except Exception:
            log.exception("dashboard refresh failed")

    def _changed(self, key: str, value: object) -> bool:
        if self.sig.get(key) == value:
            return False
        self.sig[key] = value
        return True

    def _refresh_header(self) -> None:
        f = self.feed
        if f.mode == "session":
            text, note = f"Test session #{f.session_id}", ("awaiting choice - live readings, not recording"
                                                           if f.awaiting else "")
        elif f.mode == "monitor":
            text, note = "Monitor - not recording", "live HWiNFO readings, nothing is saved"
        else:
            text = "HWiNFO not available"
            err = getattr(f.source, "error", None)
            note = f"{err or 'enable Shared Memory Support in HWiNFO'}"
        color, icon = MODE_CHIP[f.mode]
        if self._changed("mode", (text, note)):
            self.mode_chip.set_text(text)
            self.mode_chip.props(f"color={color} icon={icon}")
            self.mode_note.set_text(note)
        self.abort_btn.set_visibility(f.mode == "session")
        tl = [(s["kind"], s["status"], s["reason"], s.get("label")) for s in f.timeline]
        if self._changed("timeline", tl):
            self.timeline.clear()
            with self.timeline:
                for kind, status, reason, label in tl:
                    with ui.row().classes(f"tid-step tid-step-{status} items-center gap-1 no-wrap") as step:
                        ui.icon("hourglass_top" if kind == "awaiting"
                                else STEP_ICON.get(status, STEP_ICON["pending"]), size="xs")
                        ui.label(label or KIND_LABEL.get(kind, kind))
                    if reason:
                        step.tooltip(f"{status}: {reason}")
            self.timeline.set_visibility(bool(tl))
        st = f.status or {}
        if f.mode == "session" and f.awaiting:
            self.progress.set_value(0)
            self.progress_text.set_text("waiting for your choice - nothing is recorded, live readings only")
        elif f.mode == "session" and st:
            target = max(float(st.get("target_s") or 1), 1.0)
            el = float(st.get("elapsed_s") or 0)
            self.progress.set_value(min(el / target, 1.0))
            self.progress_text.set_text(
                f"step {st.get('index')}/{st.get('total')} {KIND_LABEL.get(st.get('kind'), st.get('kind'))}: "
                f"{fmt_mmss(el)} of max {fmt_mmss(target)} ({st.get('phase')})")
        else:
            self.progress.set_value(0)
            self.progress_text.set_text("" if f.mode == "session" else "no session running")

    def _refresh_awaiting(self) -> None:
        f = self.feed
        self.await_card.set_visibility(f.awaiting)
        if not f.awaiting:
            return
        rem = f.awaiting_remaining_s()
        self.await_countdown.set_text("Session finishes automatically in " + fmt_mmss(rem) if rem is not None
                                      else "Session finishes automatically after a timeout")

    def _refresh_game(self) -> None:
        f = self.feed
        show = f.is_game
        self.game_card.set_visibility(show)
        if not show:
            return
        name = f.game_name or "the game"
        state = f.game_state or "waiting_for_game"
        self.game_title.set_text(f"Game benchmark: {f.game_name}" if f.game_name else "Game benchmark")
        self.game_text.set_text(GAME_TEXT.get(state, state).format(game=name))
        open_seg = next((sg for sg in f.segments if sg[1] is None), None)
        in_bench = state == "benchmark" or open_seg is not None
        self.bench_banner.set_visibility(in_bench)
        if in_bench:
            t = f.frame["t_s"].iloc[-1] if len(f.frame) else None
            since = (float(t) - open_seg[0]) if (open_seg and t is not None) else 0.0
            started = f" (started at {fmt_mmss(open_seg[0])})" if open_seg else ""
            self.bench_banner.set_text(f"Benchmark running for {fmt_mmss(max(since, 0))}{started}")
        sig = tuple((a, b) for a, b in f.segments)
        if self._changed("segments", sig):
            self.seg_holder.clear()
            with self.seg_holder:
                if not sig:
                    ui.label("No benchmark segment detected yet.").classes("text-caption opacity-70")
                for i, (a, b) in enumerate(sig, 1):
                    end = "running" if b is None else f"{fmt_mmss(b)} ({fmt_mmss(b - a)} long)"
                    ui.label(f"Segment {i}: {fmt_mmss(a)} - {end}").classes("text-body2")

    def _refresh_alerts(self) -> None:
        f = self.feed
        for dom in ("cpu", "gpu"):
            alerts = [a for a in f.alerts if a.domain == dom]
            state = f.states[dom]
            sig = (state, tuple((a.kind, a.level, a.title, a.detail) for a in alerts))
            if not self._changed(f"alert_{dom}", sig):
                continue
            holder = self.alert_holders[dom]
            holder.clear()
            with holder:
                cls = f"tid-card-{state} w-full" + (" tid-throttle" if state == "throttle" else "")
                with ui.card().classes(cls):
                    with ui.row().classes("items-center gap-3"):
                        ui.label(dom.upper()).classes("text-subtitle1 font-bold")
                        ui.label(STATE_TEXT[state]).classes("text-h4 font-bold" if state == "throttle"
                                                            else "text-h5 font-bold")
                    if not alerts:
                        ui.label("No limits active").classes("opacity-80")
                    for a in alerts:
                        with ui.row().classes("items-baseline gap-2"):
                            ui.label(a.title).classes("font-bold")
                            ui.label(a.detail).classes("opacity-90")

    def _refresh_charts(self) -> None:
        f = self.feed
        if (self.seen_epoch, self.seen_version) == (f.epoch, f.version):
            return
        self.seen_epoch, self.seen_version = f.epoch, f.version
        df, dropped = f.frame, f.dropped
        fps = f.is_game and charts.has_fps(df)
        if (fps,) != self.gpu_chart_key:
            self._make_gpu_chart(fps)
        segs = f.segments if f.is_game else None
        charts.fill(self.cpu_opts, charts.CPU_SERIES, df, dropped, f.intervals["cpu"], segs)
        charts.fill(self.gpu_opts, self.gpu_series, df, dropped, f.intervals["gpu"], segs)
        self.cpu_chart.update()
        self.gpu_chart.update()

    def _refresh_tiles(self) -> None:
        f = self.feed
        for k, _ in CPU_TILES:
            v, u = f.cpu_metrics.get(k, (None, ""))
            self.tiles[k].set_text(fmt_value(v, u))
        for k, _ in GPU_TILES:
            v, u = f.gpu_metrics.get(k, (None, ""))
            self.tiles[k].set_text(fmt_value(v, u))
        self.tiles["cpu_shares"].set_text(cpu_limits_text(f.frame, f.cpu_metrics))
        self.tiles["gpu_shares"].set_text(gpu_limits_text(f.frame, f.gpu_metrics))

    def _refresh_events(self) -> None:
        ev = self.feed.display_events()
        sig = (len(ev), ev[-1]["message"] if ev else "", self.feed.epoch)
        if self._changed("events", sig):
            self.event_table.rows = [{"n": i, "t_s": e["t_s"], "kind": e["kind"], "message": e["message"]}
                                     for i, e in enumerate(ev)]
            self.event_table.update()


def dashboard_page(feed: Feed) -> None:
    with page_frame("Dashboard", "/"):
        Dashboard(feed).build()
