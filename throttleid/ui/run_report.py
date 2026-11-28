"""Run report page ('/run/{session_id}'): is this PC throttling, how badly, and why?"""
from __future__ import annotations

import logging
from datetime import datetime

from nicegui import run, ui

from throttleid import storage

from . import charts
from .common import DATA_DIR, DB_PATH, confirm_delete, fmt_mmss, fmt_value, page_frame

log = logging.getLogger("throttleid.report")

KIND_LABEL = {"idle": "Idle", "cinebench": "Cinebench", "prime95": "Prime95", "furmark": "FurMark",
              "cooldown": "Cooldown"}
VERDICT_TEXT = {"throttle": "THROTTLING", "limited": "LIMITED", "ok": "OK", "n/a": "Not tested"}
VERDICT_COLOR = {"throttle": "negative", "limited": "warning", "ok": "positive", "n/a": "grey"}
LEVEL_ICON = {"throttle": ("local_fire_department", "text-red-500"), "limited": ("warning", "text-amber-500"),
              "ok": ("check_circle", "text-green-500"), "info": ("info", "text-blue-400"),
              "error": ("error", "text-red-500")}
LEVEL_ORDER = {"error": 0, "throttle": 1, "limited": 2, "info": 3, "ok": 4}
STATUS_COLOR = {"done": "positive", "running": "primary", "failed": "negative", "aborted": "warning"}
GPU_KINDS = {"furmark"}

CSS = """
.tid-card-na { background: #475569 !important; color: #f1f5f9 !important; }
.tid-card-throttle.tid-throttle { box-shadow: none; }
.tid-metric { min-width: 210px; max-width: 280px; flex: 1 1 210px; }
"""


def _fresh_analyse(session_id: int):
    """Runs in a worker thread: own SQLite connection, heavy pandas work."""
    from throttleid import report  # imported lazily so the app still starts if report.py is missing
    conn = storage.connect(DB_PATH)
    try:
        return report.analyse_session(conn, session_id, DATA_DIR)
    finally:
        conn.close()


def _fmt_dt(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def _duration(session: dict) -> float | None:
    try:
        return (datetime.fromisoformat(session["ended_at"]) - datetime.fromisoformat(session["started_at"])).total_seconds()
    except (TypeError, ValueError, KeyError):
        return None


def _findings(findings: list, empty: str = "") -> None:
    if not findings:
        if empty:
            ui.label(empty).classes("opacity-70")
        return
    for f in sorted(findings, key=lambda x: LEVEL_ORDER.get(x.level, 9)):
        icon, color = LEVEL_ICON.get(f.level, LEVEL_ICON["info"])
        with ui.row().classes("items-start gap-2 no-wrap w-full"):
            ui.icon(icon, size="sm").classes(color)
            with ui.column().classes("gap-0"):
                ui.label(f.title).classes("font-bold")
                if f.detail:
                    ui.label(f.detail).classes("opacity-80 text-body2")


def _verdict_chip(domain: str, level: str) -> None:
    ui.chip(f"{domain.upper()}: {VERDICT_TEXT.get(level, level)}", color=VERDICT_COLOR.get(level, "grey")
            ).props("dense square text-color=white")


def _verdict_card(domain: str, level: str, findings: list) -> None:
    css = {"throttle": "tid-card-throttle tid-throttle", "limited": "tid-card-limited",
           "ok": "tid-card-ok"}.get(level, "tid-card-na")
    with ui.card().classes(f"w-1/2 {css}").style("min-width: 340px; flex: 1 1 0"):
        with ui.row().classes("items-center gap-3"):
            ui.label(domain.upper()).classes("text-subtitle1 font-bold")
            ui.label(VERDICT_TEXT.get(level, level)).classes("text-h4 font-bold")
        dom_f = [f for f in findings if f.domain == domain]
        mine = ([f for f in dom_f if f.level in ("error", "throttle", "limited")]
                or [f for f in dom_f if f.level == "ok"] or dom_f)
        mine.sort(key=lambda x: LEVEL_ORDER.get(x.level, 9))
        if level == "n/a":
            ui.label("No test exercised this component in this session.").classes("opacity-90")
        elif not mine:
            ui.label("No limits detected.").classes("opacity-90")
        for f in mine[:4]:
            with ui.column().classes("gap-0"):
                ui.label(f.title).classes("font-bold")
                if f.detail:
                    ui.label(f.detail).classes("opacity-90 text-body2")


def _metric_cards(rows: list) -> None:
    if not rows:
        ui.label("No metrics for this test.").classes("opacity-70")
        return
    with ui.row().classes("w-full gap-3 items-stretch"):
        for r in rows:
            color = {"good": "text-green-500", "bad": "text-red-500"}.get(r.status, "")
            with ui.card().classes("tid-metric p-3 gap-1"):
                ui.label(r.label).classes("text-caption opacity-70")
                ui.label(fmt_value(r.value, r.unit)).classes(f"text-h6 font-bold {color}")
                if r.meaning:
                    ui.label(r.meaning).classes("text-caption opacity-70").style("line-height: 1.25")


def _event_table(events: list[dict]) -> None:
    with ui.column().classes("w-full"):
        if not events:
            ui.label("No events recorded.").classes("opacity-70")
            return
        rows = [{"n": i, "t_s": round(e.get("t_s") or 0, 1), "kind": e.get("kind", ""),
                 "message": e.get("message", "")} for i, e in enumerate(events)]
        ui.table(columns=[{"name": "t", "label": "t (s)", "field": "t_s", "align": "left"},
                          {"name": "kind", "label": "Event", "field": "kind", "align": "left"},
                          {"name": "msg", "label": "Details", "field": "message", "align": "left"}],
                 rows=rows, row_key="n", pagination={"rowsPerPage": 10}).classes("w-full").props("dense flat")


def test_domain(kind: str) -> str:
    """The component a test is about: GPU for GPU loads, CPU for everything else."""
    return "gpu" if kind in GPU_KINDS else "cpu"


def test_domains(kind: str) -> tuple[str, ...]:
    """Domains a test reports on: game tests cover both CPU and GPU."""
    return ("cpu", "gpu") if kind == "game" else (test_domain(kind),)


def test_label(t: dict) -> str:
    """Display name of a test: the game name for game tests, else the kind's label."""
    kind = t.get("kind", "?")
    if kind == "game":
        return (t.get("label") or "").strip() or "Game"
    return KIND_LABEL.get(kind, kind)


def _metric_value(m: dict, key: str):
    v = m.get(key)
    if isinstance(v, dict):
        return v.get("value")
    if isinstance(v, (tuple, list)):
        return v[0] if v else None
    return v


def _segments(tr) -> list[list]:
    """Benchmark segments [start_s, end_s] of a game test: from events, else from bench_* metrics."""
    df = tr.df
    t_end = float(df["t_s"].iloc[-1]) if df is not None and len(df) and "t_s" in df.columns else None
    segs = charts.segments_from_events(tr.events or [], t_end)
    if segs:
        return segs
    # segments the report found itself (state machine replay / whole-recording fallback)
    rep_segs = (getattr(tr, "extra", None) or {}).get("segments") or []
    if rep_segs and t_end is not None:
        return [[float(a), float(t_end if b is None else b)] for a, b in rep_segs]
    for m in (getattr(tr, "gpu_metrics", None) or {}, getattr(tr, "cpu_metrics", None) or {}):
        a, b = _metric_value(m, "bench_start_s"), _metric_value(m, "bench_end_s")
        if a is not None and b is not None and a == a and b == b:
            return [[float(a), float(b)]]
    return []


def _chart(tr, domain: str) -> None:
    """The domain's telemetry chart over the whole test, with throttle/limit shading."""
    df = tr.df
    if df is None or not len(df):
        ui.label("No telemetry recorded for this test.").classes("opacity-70")
        return
    if "t_s" not in df.columns:
        df = df.assign(t_s=range(len(df)))
    ivs = [[iv.start_s, iv.end_s, False, iv.level] for iv in tr.timeline if iv.domain == domain]
    game = tr.test.get("kind") == "game"
    fps = game and domain == "gpu" and charts.has_fps(df)
    opts, series = ((charts.gpu_game_options(), charts.GPU_GAME_SERIES) if fps else
                    (charts.gpu_options(), charts.GPU_SERIES) if domain == "gpu"
                    else (charts.cpu_options(), charts.CPU_SERIES))
    segs = _segments(tr) if game else None
    charts.fill(opts, series, df, 0, ivs, segs)
    ui.echart(opts).classes("w-full").style(f"height: {charts.GAME_CHART_HEIGHT if fps else charts.CHART_HEIGHT}px")


def _lazy_expansion(title: str, icon: str, build) -> None:
    """Collapsed section whose content is only built the first time it is opened."""
    done = {"v": False}

    def on_open(e) -> None:
        if e.value and not done["v"]:
            done["v"] = True
            with body:
                build()

    with ui.expansion(title, icon=icon, on_value_change=on_open).classes("w-full"):
        body = ui.column().classes("w-full gap-2")


def _test_panel(tr, label: str) -> None:
    t = tr.test
    domains = test_domains(t.get("kind", ""))
    with ui.column().classes("w-full gap-3"):
        with ui.row().classes("items-center gap-2"):
            for domain in domains:
                lvl = tr.verdict.get(domain)
                if lvl and lvl != "n/a":
                    _verdict_chip(domain, lvl)
            ui.chip(t.get("status") or "?", color=STATUS_COLOR.get(t.get("status"), "grey")
                    ).props("dense square text-color=white")
            bits = []
            if t.get("kind") == "game":
                segs = _segments(tr)
                if segs:
                    bits.append("benchmark " + ", ".join(f"{fmt_mmss(a)}-{fmt_mmss(b)}" for a, b in segs))
                else:
                    bits.append("no benchmark segment detected - metrics cover the whole in-game period")
            if t.get("stop_reason"):
                bits.append(f"stop reason: {t['stop_reason']}")
            if t.get("score") is not None:
                bits.append(f"score: {t['score']:,.0f}")
            df = tr.df
            if df is not None and len(df) and "t_s" in df.columns:
                bits.append(f"duration {fmt_mmss(float(df['t_s'].iloc[-1]))}")
            ui.label("  ·  ".join(bits)).classes("opacity-80")
        # Results first: this test's findings for its own component (+ system-level ones such as
        # Prime95 errors), then its metrics. Charts and events stay folded away until asked for.
        for domain in domains:
            mine = [f for f in tr.findings if f.domain in (domain, "system")]
            if domain != domains[0]:  # system-level findings are listed once
                mine = [f for f in mine if f.domain == domain]
            with ui.card().classes("w-full gap-2"):
                ui.label(f"{domain.upper()} results").classes("text-subtitle1 font-bold")
                _findings(mine, empty="No limits detected in this test.")
        _metric_cards(tr.metric_rows)
        for domain in domains:
            _lazy_expansion(f"{domain.upper()} telemetry chart", "show_chart",
                            lambda d=domain: _chart(tr, d))
        _lazy_expansion(f"Event log ({len(tr.events)})", "list", lambda: _event_table(tr.events))


def _error_card(title: str, detail: str) -> None:
    with ui.card().classes("w-full tid-card-throttle"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("error", size="lg")
            ui.label(title).classes("text-h5 font-bold")
        ui.label(detail).classes("opacity-90")
    ui.button("Back to History", icon="arrow_back", on_click=lambda: ui.navigate.to("/history")).props("flat")


def _tab_names(tests: list) -> list[str]:
    base = [test_label(tr.test) for tr in tests]
    total = {n: base.count(n) for n in base}
    seen: dict[str, int] = {}
    names = []
    for name in base:
        seen[name] = seen.get(name, 0) + 1
        names.append(f"{name} {seen[name]}" if total[name] > 1 else name)
    return names


def _render(rep) -> None:
    s = rep.session
    tests = rep.tests
    with ui.card().classes("w-full"):
        with ui.row().classes("items-center gap-3 w-full"):
            ui.button(icon="arrow_back", on_click=lambda: ui.navigate.to("/history")).props("flat round dense")
            ui.label(f"Session #{s['id']}").classes("text-h5 font-bold")
            ui.chip(s.get("status") or "?", color=STATUS_COLOR.get(s.get("status"), "grey")
                    ).props("dense square text-color=white")
            ui.link("History", "/history").classes("text-caption")
            ui.space()
            ui.button("Delete session", icon="delete", color="negative",
                      on_click=lambda: confirm_delete([s["id"]], lambda: ui.navigate.to("/history"))
                      ).props("outline dense")
        facts = [("Started", _fmt_dt(s.get("started_at"))), ("Ended", _fmt_dt(s.get("ended_at"))),
                 ("Duration", fmt_mmss(rep.summary.get("duration_s") or _duration(s))), ("Power plan", s.get("power_plan") or "-"),
                 ("Ambient", "-" if s.get("ambient_c") is None else f"{s['ambient_c']:.1f} °C"),
                 ("On AC", "-" if s.get("on_ac") is None else ("yes" if s["on_ac"] else "no")),
                 ("Tests", ", ".join(test_label(tr.test) for tr in tests) or "none")]
        score = rep.summary.get("cinebench_score") or next((tr.test["score"] for tr in tests
                      if tr.test.get("kind") == "cinebench" and tr.test.get("score") is not None), None)
        if score is not None:
            facts.append(("Cinebench score", f"{score:,.0f}"))
        with ui.row().classes("gap-x-8 gap-y-1"):
            for k, v in facts:
                with ui.column().classes("gap-0"):
                    ui.label(k).classes("text-caption opacity-70")
                    ui.label(str(v)).classes("font-medium")
        if s.get("notes") and not str(s["notes"]).startswith("tests="):
            ui.label(s["notes"]).classes("text-caption opacity-70")

    with ui.row().classes("w-full gap-3 no-wrap items-stretch"):
        for dom in ("cpu", "gpu"):
            _verdict_card(dom, rep.verdict.get(dom, "n/a"), rep.findings)

    if rep.findings:
        with ui.card().classes("w-full gap-2"):
            ui.label("All findings").classes("text-h6")
            _findings(rep.findings)

    if not tests:
        ui.label("No tests were recorded for this session.").classes("opacity-70")
        return
    names = _tab_names(tests)
    built: set[int] = set()
    holders: list = []

    def build(value) -> None:
        name = value if isinstance(value, str) else getattr(value, "_props", {}).get("name")
        if name not in names:
            return
        i = names.index(name)
        if i in built or i >= len(holders):  # change events can fire while the tabs are still being created
            return
        built.add(i)
        with holders[i]:
            try:
                _test_panel(tests[i], names[i])
            except Exception as exc:  # keep other tabs usable
                log.exception("rendering test tab failed")
                _error_card("Could not render this test", f"{type(exc).__name__}: {exc}")

    with ui.tabs(on_change=lambda e: build(e.value)).classes("w-full").props("align=left") as tabs:
        tab_objs = [ui.tab(n) for n in names]
    with ui.tab_panels(tabs, value=tab_objs[0]).classes("w-full bg-transparent") as panels:
        for tab in tab_objs:
            with ui.tab_panel(tab).classes("p-0 pt-3"):
                holders.append(ui.column().classes("w-full gap-3"))

    build(names[0])


async def run_report_page(session_id: int) -> None:
    ui.add_css(CSS)
    with page_frame(f"Session #{session_id}", "/history"):
        holder = ui.column().classes("w-full gap-3")
        with holder:
            with ui.row().classes("items-center gap-3"):
                ui.spinner(size="lg")
                ui.label(f"Analysing session #{session_id}...").classes("text-subtitle1")
        await ui.context.client.connected()
        try:
            rep = await run.io_bound(_fresh_analyse, session_id)
        except Exception as exc:
            log.exception("analyse_session failed")
            holder.clear()
            with holder:
                _error_card(f"Could not analyse session #{session_id}", f"{type(exc).__name__}: {exc}")
            return
        holder.clear()
        with holder:
            if rep is None or not rep.session or rep.session.get("status") == "missing" or not rep.session.get("started_at"):
                _error_card("Session not found", f"There is no session #{session_id} in the database.")
            else:
                try:
                    _render(rep)
                except Exception as exc:
                    log.exception("rendering report failed")
                    _error_card("Could not render the report", f"{type(exc).__name__}: {exc}")
