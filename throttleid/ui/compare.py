"""Run comparison page ('/compare/{id_a}/{id_b}'): did thermal performance improve?"""
from __future__ import annotations

import logging
from datetime import datetime

from nicegui import run, ui

from throttleid import compare as C
from throttleid import storage

from . import charts
from .common import DATA_DIR, DB_PATH, fmt_value, page_frame, running_session_id
from .run_report import CSS as REPORT_CSS
from .run_report import VERDICT_COLOR, VERDICT_TEXT, _lazy_expansion, _segments, test_domains, test_label

log = logging.getLogger("throttleid.compare")

OUTCOME_LABEL = {
    "improved": "THERMAL PERFORMANCE IMPROVED",
    "regressed": "THERMAL PERFORMANCE REGRESSED",
    "mixed": "MIXED THERMAL RESULTS",
    "unchanged": "NO SIGNIFICANT CHANGE",
}
OUTCOME_CARD = {
    "improved": "tid-card-ok",
    "regressed": "tid-card-throttle",
    "mixed": "tid-card-limited",
    "unchanged": "tid-card-na",
}
DELTA_COLOR = {
    "improved": "text-green-400",
    "regressed": "text-red-400",
    "unchanged": "opacity-75",
    "neutral": "opacity-60",
    "not_comparable": "text-amber-400",
}
DELTA_BADGE = {
    "improved": ("Improved", "positive"),
    "regressed": ("Regressed", "negative"),
    "unchanged": ("Unchanged", "grey"),
    "neutral": ("Reference", "grey"),
    "not_comparable": ("Not comparable", "warning"),
}


def _fresh_compare(id_a: int, id_b: int) -> C.SessionComparison:
    conn = storage.connect(DB_PATH)
    try:
        return C.compare_sessions(conn, id_a, id_b, DATA_DIR)
    finally:
        conn.close()


def _fmt_dt(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


# a percentage change only means something for absolute quantities (not temperatures or shares)
PCT_UNITS = {"W", "MHz", "FPS", "pts", "s", "RPM", "ms"}
# rows always shown; the rest of the reference rows sit behind "Show all metrics"
KEY_ROWS = (set(C.HEADLINE_PRIORITY) | C.CPU_TEMP_KEYS | C.GPU_TEMP_KEYS | C.FPS_KEYS
            | {"gpu_mem_junction_max_c", "idle_tctl_c", "idle_gpu_temp_c"})


def _fmt_val(v: float | None, unit: str) -> str:
    if v is not None and v == v and unit == "RPM":
        return f"{v:,.0f} RPM"
    return fmt_value(v, unit)


def _fmt_delta(d: C.MetricDelta) -> str:
    if d.delta is None:
        return "-"
    sign = "+" if d.delta > 0 else ""
    if d.unit in ("s", "RPM"):
        return f"{sign}{d.delta:,.0f} {d.unit}"
    return f"{sign}{d.delta:,.1f} {d.unit}".strip()


def _fmt_pct(d: C.MetricDelta) -> str:
    if d.pct is None or d.unit not in PCT_UNITS:
        return "-"
    sign = "+" if d.pct > 0 else ""
    return f"{sign}{d.pct:.1f}%"


def _session_chips(tag: str, sess: dict) -> None:
    sid = sess.get("id")
    with ui.row().classes("items-center gap-2 flex-wrap"):
        ui.button(f"{tag}: Run #{sid}", on_click=lambda s=sid: ui.navigate.to(f"/run/{s}")
                  ).props("dense outline no-caps")
        bits = [_fmt_dt(sess.get("started_at"))]
        if sess.get("power_plan"):
            bits.append(sess["power_plan"])
        if sess.get("ambient_c") is not None:
            bits.append(f"ambient {sess['ambient_c']:.1f} °C")
        if sess.get("on_ac") is not None:
            bits.append("AC" if sess["on_ac"] else "Battery")
        ui.label(" · ".join(bits)).classes("text-caption opacity-80")


def _phase_bar(label: str, bd: C.PhaseBreakdown | None) -> None:
    if bd is None:
        return
    with ui.row().classes("w-full items-center gap-3 no-wrap"):
        ui.label(label).classes("text-caption font-bold w-16 shrink-0")
        # no-wrap: Quasar's .flex wraps, and rounded shares can sum to 100.1% (pushed the last part to a
        # second row, halving both rows)
        with ui.element("div").classes("w-full h-5 rounded overflow-hidden flex no-wrap bg-slate-800"):
            if bd.thermal_pct > 0:
                ui.element("div").style(f"width: {bd.thermal_pct}%; background: #ef4444").tooltip(
                    f"Thermal limit: {bd.thermal_pct:.1f}%")
            if bd.power_pct > 0:
                ui.element("div").style(f"width: {bd.power_pct}%; background: #c026d3").tooltip(
                    f"Power budget (STAPM / power limit): {bd.power_pct:.1f}%")
            if bd.limited_pct > 0:
                ui.element("div").style(f"width: {bd.limited_pct}%; background: #f59e0b").tooltip(
                    f"Power/current limited: {bd.limited_pct:.1f}%")
            if bd.free_pct > 0:
                ui.element("div").style(f"width: {bd.free_pct}%; background: #22c55e; opacity: 0.65").tooltip(
                    f"Unthrottled: {bd.free_pct:.1f}%")
        ui.label(
            f"{bd.thermal_pct:.0f}% thermal · {bd.power_pct:.0f}% power · {bd.limited_pct:.0f}% lim · "
            f"{bd.free_pct:.0f}% free"
        ).classes("text-caption opacity-80 w-64 shrink-0 text-right")


def _delta_table(deltas: list[C.MetricDelta], id_a: int, id_b: int) -> None:
    cols = [
        {"name": "label", "label": "Metric", "field": "label", "align": "left"},
        {"name": "a", "label": f"Run #{id_a}", "field": "a", "align": "right"},
        {"name": "b", "label": f"Run #{id_b}", "field": "b", "align": "right"},
        {"name": "delta", "label": "Δ", "field": "delta", "align": "right"},
        {"name": "pct", "label": "%", "field": "pct", "align": "right"},
        {"name": "verdict", "label": "Verdict", "field": "verdict", "align": "left"},
        {"name": "note", "label": "Notes", "field": "note", "align": "left"},
    ]
    rows, hidden = [], 0
    for d in deltas:
        both_zero = (d.a or 0.0) == 0.0 and (d.b or 0.0) == 0.0
        key_row = d.outcome in ("improved", "regressed", "not_comparable") or (d.key in KEY_ROWS and not both_zero)
        hidden += not key_row
        v_text = DELTA_BADGE.get(d.outcome, (d.outcome, "grey"))[0]
        rows.append({
            "key": d.key,
            "label": d.label,
            "a": _fmt_val(d.a, d.unit),
            "b": _fmt_val(d.b, d.unit),
            "delta": _fmt_delta(d),
            "pct": _fmt_pct(d),
            "verdict": v_text,
            "outcome": d.outcome,
            "note": d.note,
            "key_row": key_row,
        })
    tbl = ui.table(columns=cols, rows=[r for r in rows if r["key_row"]], row_key="key",
                   pagination={"rowsPerPage": 0}).classes("w-full").props("dense flat hide-bottom")
    if hidden:
        def toggle(e) -> None:
            tbl.rows = rows if e.value else [r for r in rows if r["key_row"]]
            tbl.update()
        ui.switch(f"Show all metrics ({hidden} more, reference only)", on_change=toggle).props("dense")
    tbl.add_slot("body-cell-verdict", r"""
        <q-td :props="props">
            <span :class="{
                'text-green-400 font-bold': props.row.outcome === 'improved',
                'text-red-400 font-bold': props.row.outcome === 'regressed',
                'text-amber-400': props.row.outcome === 'not_comparable',
                'opacity-60': props.row.outcome === 'neutral' || props.row.outcome === 'unchanged',
            }">{{ props.value }}</span>
        </q-td>
    """)


def _overlaid_chart(tc: C.TestComparison, domain: str, id_a: int, id_b: int) -> None:
    df_a = tc.test_a.df if tc.test_a is not None else None
    df_b = tc.test_b.df if tc.test_b is not None else None
    if (df_a is None or not len(df_a)) and (df_b is None or not len(df_b)):
        ui.label("No telemetry recorded for this test.").classes("opacity-70")
        return

    def norm(df):
        if df is None or not len(df):
            return None
        return df.assign(t_s=range(len(df))) if "t_s" not in df.columns else df

    df_a, df_b = norm(df_a), norm(df_b)
    ivs_a = [[iv.start_s, iv.end_s, False, iv.level, iv.kind] for iv in (tc.test_a.timeline if tc.test_a else [])
             if iv.domain == domain]
    ivs_b = [[iv.start_s, iv.end_s, False, iv.level, iv.kind] for iv in (tc.test_b.timeline if tc.test_b else [])
             if iv.domain == domain]

    game = tc.kind == "game"
    has_fps = game and domain == "gpu" and ((df_a is not None and charts.has_fps(df_a)) or
                                            (df_b is not None and charts.has_fps(df_b)))
    segs_a = _segments(tc.test_a) if (game and tc.test_a) else None
    segs_b = _segments(tc.test_b) if (game and tc.test_b) else None

    if has_fps:
        series = charts.GPU_GAME_SERIES
        axis_names = ["W", "MHz", "°C", "flag"]
        axis_extra = [{}, {}, {}, {"min": 0, "max": 1, "scale": False}]
    elif domain == "gpu":
        series = charts.GPU_SERIES
        axis_names = ["W", "MHz", "°C", "flag"]
        axis_extra = [{}, {}, {}, {"min": 0, "max": 1, "scale": False}]
    else:
        series = charts.CPU_SERIES
        axis_names = ["MHz", "W", "°C", "%"]
        axis_extra = [{}, {}, {}, {"min": 0, "scale": False}]

    la, lb = f"Run #{id_a}", f"Run #{id_b}"
    opts = charts.build_compare_options(series, axis_names, axis_extra, la, lb, has_fps_grid=has_fps)

    def bench_offset(segs) -> float:
        return float(segs[0][0]) if segs else 0.0

    def render(align_bench: bool) -> None:
        oa = bench_offset(segs_a) if (game and align_bench) else 0.0
        ob = bench_offset(segs_b) if (game and align_bench) else 0.0
        charts.fill_compare(opts, series, df_a, ivs_a, segs_a, df_b, ivs_b, segs_b, offset_a=oa, offset_b=ob)

    render(align_bench=game)
    height = charts.COMPARE_GAME_CHART_HEIGHT if has_fps else charts.COMPARE_CHART_HEIGHT
    if game:
        def on_toggle(e) -> None:
            render(align_bench=not e.value)
            chart.update()
        ui.switch("Align on test start", value=False, on_change=on_toggle).props("dense")

    chart = ui.echart(opts).classes("w-full").style(f"height: {height}px")
    charts.attach_run_legend_toggle(chart, la, lb)


def _render(cmp: C.SessionComparison, id_a: int, id_b: int) -> None:
    ui.add_css(REPORT_CSS)
    sa, sb = cmp.session_a.session, cmp.session_b.session

    # Header
    with ui.card().classes("w-full"):
        with ui.row().classes("w-full items-center gap-4 flex-wrap"):
            ui.label(f"Compare Run #{id_a} vs Run #{id_b}").classes("text-h5 font-bold")
            ui.space()
            ui.button("Swap A / B", icon="swap_horiz",
                      on_click=lambda: ui.navigate.to(f"/compare/{id_b}/{id_a}")).props("outline dense")
            ui.button("Back to History", icon="arrow_back",
                      on_click=lambda: ui.navigate.to("/history")).props("flat dense")
        with ui.column().classes("gap-1 mt-1"):
            _session_chips("Baseline A", sa)
            _session_chips("Current B", sb)

    # Context warnings
    if cmp.context_warnings:
        with ui.card().classes("w-full tid-card-limited"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("warning", size="sm")
                ui.label("Run conditions differ").classes("font-bold")
            for w in cmp.context_warnings:
                ui.label(f"• {w}").classes("text-body2")

    # Overall verdict card + headline deltas
    card_cls = OUTCOME_CARD.get(cmp.overall_outcome, "tid-card-na")
    with ui.card().classes(f"w-full {card_cls}"):
        ui.label(OUTCOME_LABEL.get(cmp.overall_outcome, cmp.overall_outcome)).classes("text-h5 font-bold")
        with ui.row().classes("items-center gap-4 flex-wrap"):
            for dom in ("cpu", "gpu"):
                va = cmp.session_a.verdict.get(dom, "n/a")
                vb = cmp.session_b.verdict.get(dom, "n/a")
                if va == "n/a" and vb == "n/a":
                    continue
                at_limit = va == vb == "throttle" and any(tc.regime.get(dom) == "at_limit" for tc in cmp.tests)
                ui.label(
                    f"{dom.upper()}: {VERDICT_TEXT.get(va, va)} → {VERDICT_TEXT.get(vb, vb)} "
                    f"({cmp.domain_outcomes.get(dom, 'unchanged')})"
                    + (" · at the thermal limit in both; judged on power/clock" if at_limit else "")
                ).classes("text-subtitle1 font-semibold")

    if cmp.headline:
        with ui.row().classes("w-full gap-3 items-stretch"):
            for d in cmp.headline:
                col = DELTA_COLOR.get(d.outcome, "")
                with ui.card().classes("tid-metric p-3 gap-1"):
                    ui.label(f"{d.label} · {d.test}" if d.test else d.label).classes("text-caption opacity-70")
                    ui.label(f"{_fmt_delta(d)} ({_fmt_pct(d)})").classes(f"text-h6 font-bold {col}")
                    ui.label(f"#{id_a}: {_fmt_val(d.a, d.unit)} → #{id_b}: {_fmt_val(d.b, d.unit)}").classes(
                        "text-caption opacity-75")

    # Per-test comparison panels
    for tc in cmp.tests:
        title = test_label({"kind": tc.kind, "label": tc.label})
        if tc.occurrence > 0:
            title = f"{title} ({tc.occurrence + 1})"
        only = "only in Run A" if tc.test_b is None else ("only in Run B" if tc.test_a is None else "")
        with ui.card().classes("w-full gap-3" + (" opacity-70" if only else "")):
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                ui.label(title).classes("text-h6 font-bold")
                if only:
                    ui.chip(only, color="grey").props("dense square text-color=white")
                else:
                    for dom in test_domains(tc.kind):
                        va, vb = tc.verdict_a.get(dom, "n/a"), tc.verdict_b.get(dom, "n/a")
                        if va != "n/a" or vb != "n/a":
                            ui.chip(f"{dom.upper()}: {VERDICT_TEXT.get(va, va)} → {VERDICT_TEXT.get(vb, vb)}",
                                    color=VERDICT_COLOR.get(vb, "grey")).props("dense square text-color=white")

            if only:
                ui.label(f"No matching {title} test in the other run.").classes("opacity-80")
                continue

            for dom in test_domains(tc.kind):
                if tc.regime.get(dom) == "at_limit":
                    ui.label(
                        f"{dom.upper()}: Both runs at the thermal limit — judged on power/clock at the limit; "
                        "temperatures shown for reference."
                    ).classes("text-caption text-amber-300")
                ba, bb = tc.breakdown.get(dom, (None, None))
                if ba is not None or bb is not None:
                    with ui.column().classes("w-full gap-1"):
                        ui.label(f"{dom.upper()} phase breakdown").classes("text-caption opacity-70 font-semibold")
                        _phase_bar(f"Run #{id_a}", ba)
                        _phase_bar(f"Run #{id_b}", bb)

            if tc.deltas:
                _delta_table(tc.deltas, id_a, id_b)
            if tc.kind not in ("idle", "cooldown"):
                for dom in test_domains(tc.kind):
                    _lazy_expansion(
                        f"{dom.upper()} overlaid telemetry chart", "show_chart",
                        lambda t=tc, d=dom: _overlaid_chart(t, d, id_a, id_b),
                    )


async def compare_page(id_a: int, id_b: int) -> None:
    with page_frame(f"Compare #{id_a} vs #{id_b}", "/history"):
        if id_a == id_b:
            ui.label("Select two different sessions to compare.").classes("text-h6")
            ui.button("Back to History", on_click=lambda: ui.navigate.to("/history")).props("outline")
            return
        running = running_session_id()
        if running in (id_a, id_b):
            ui.label(f"Session #{running} is currently running; wait for it to finish before comparing.").classes(
                "text-h6 text-amber-400")
            ui.button("Back to History", on_click=lambda: ui.navigate.to("/history")).props("outline")
            return
        conn = storage.connect(DB_PATH)
        try:
            ids = {r["id"] for r in storage.list_sessions(conn)}
        finally:
            conn.close()
        if id_a not in ids or id_b not in ids:
            ui.label(f"Session #{id_a if id_a not in ids else id_b} was not found.").classes("text-h6")
            ui.button("Back to History", on_click=lambda: ui.navigate.to("/history")).props("outline")
            return

        with ui.row().classes("items-center gap-3 p-4") as loading:
            ui.spinner(size="lg")
            ui.label(f"Comparing Run #{id_a} vs Run #{id_b}...").classes("text-subtitle1")
        body = ui.column().classes("w-full gap-3")
        try:
            cmp = await run.io_bound(_fresh_compare, id_a, id_b)
        except Exception as exc:  # noqa: BLE001
            log.exception("compare_page failed for %s vs %s", id_a, id_b)
            loading.delete()
            with body:
                ui.label(f"Comparison failed: {exc}").classes("text-red-400")
            return
        loading.delete()
        with body:
            _render(cmp, id_a, id_b)
