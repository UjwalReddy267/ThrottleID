"""History page ('/history'): sessions list (click opens /run/{id}) and cross-session comparison."""
from __future__ import annotations

from nicegui import ui

from throttleid import storage

from .charts import AXIS, GRID_LINE
from .common import ALL_TESTS, DATA_DIR, confirm_delete, fmt_value, get_conn, page_frame


def metrics_columns(tests: list[dict]) -> tuple[list[dict], list[dict]]:
    """Table columns (one per test) and rows (one per metric name)."""
    conn = get_conn()
    per_test = {t["id"]: storage.get_metrics(conn, t["id"]) for t in tests}
    names = sorted({n for m in per_test.values() for n in m})
    cols = [{"name": "metric", "label": "Metric", "field": "metric", "align": "left"}]
    cols += [{"name": f"t{t['id']}", "label": f"{t['kind']} #{t['id']}", "field": f"t{t['id']}",
              "align": "right"} for t in tests]
    rows = []
    for n in names:
        row: dict = {"metric": n}
        for t in tests:
            m = per_test[t["id"]].get(n)
            row[f"t{t['id']}"] = fmt_value(m["value"], m["unit"]) if m else ""
        rows.append(row)
    return cols, rows


class HistoryPage:
    def __init__(self, preselect: int | None) -> None:
        self.preselect = preselect

    def build(self) -> None:
        conn = get_conn()
        sessions = storage.list_sessions(conn)
        if not sessions:
            ui.label("No sessions recorded yet. Start one from Setup.").classes("text-subtitle1")
            return
        rows = [{"id": s["id"], "started_at": s["started_at"], "ended_at": s["ended_at"] or "",
                 "status": s["status"], "power_plan": s["power_plan"] or "",
                 "ambient_c": s["ambient_c"], "on_ac": "" if s["on_ac"] is None else bool(s["on_ac"])}
                for s in sessions]
        cols = [{"name": k, "label": k, "field": k, "align": "left", "sortable": True}
                for k in ("id", "started_at", "ended_at", "status", "power_plan", "ambient_c", "on_ac")]
        with ui.card().classes("w-full"):
            with ui.row().classes("w-full items-center gap-2"):
                ui.label("Sessions").classes("text-h6")
                ui.space()
                self.compare_btn = ui.button("Compare (select 2)", icon="compare_arrows", color="primary",
                                             on_click=self._compare_selected).props("outline dense")
                self.del_btn = ui.button("Delete selected", icon="delete", color="negative",
                                         on_click=self._delete_selected).props("outline dense")
            self.table = ui.table(columns=cols, rows=rows, row_key="id", selection="multiple",
                                  pagination={"rowsPerPage": 6}, on_select=self._on_select
                                  ).classes("w-full cursor-pointer").props("dense flat")
            self.table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))
        self.compare_btn.set_enabled(False)
        self.del_btn.set_enabled(False)
        ui.label("Click a session to open its report; tick two sessions to compare them, or any to delete them.").classes(
            "text-caption opacity-70")
        self._build_compare()
        if self.preselect in {r["id"] for r in rows}:
            ui.navigate.to(f"/run/{self.preselect}")

    def _on_select(self, _e=None) -> None:
        n = len(self.table.selected)
        self.del_btn.set_enabled(n > 0)
        self.del_btn.set_text(f"Delete selected ({n})" if n else "Delete selected")
        self.compare_btn.set_enabled(n == 2)
        if n == 2:
            a, b = sorted(int(r["id"]) for r in self.table.selected)
            self.compare_btn.set_text(f"Compare #{a} vs #{b}")
        else:
            self.compare_btn.set_text("Compare (select 2)")

    def _compare_selected(self) -> None:
        if len(self.table.selected) != 2:
            return
        a, b = sorted(int(r["id"]) for r in self.table.selected)
        ui.navigate.to(f"/compare/{a}/{b}")

    def _delete_selected(self) -> None:
        confirm_delete([r["id"] for r in self.table.selected], lambda: ui.navigate.to("/history"))

    def _build_compare(self) -> None:
        conn = get_conn()
        names = [r["name"] for r in conn.execute("SELECT DISTINCT name FROM metrics ORDER BY name").fetchall()]
        with ui.card().classes("w-full"):
            ui.label("Metric trend").classes("text-h6")
            if not names:
                ui.label("No metrics recorded yet.")
                return
            with ui.row().classes("items-center gap-4"):
                self.kind = ui.select(ALL_TESTS + ["cooldown"], value="prime95", label="Test kind",
                                      on_change=self.update_compare).classes("w-48")
                default = "watts_at_tjmax_w" if "watts_at_tjmax_w" in names else names[0]
                self.metric = ui.select(names, value=default, label="Metric",
                                        on_change=self.update_compare).classes("w-72")
            self.compare_note = ui.label("").classes("text-caption opacity-70")
            self.compare = ui.echart({
                "backgroundColor": "transparent", "textStyle": {"color": AXIS}, "animation": False,
                "tooltip": {"trigger": "axis"}, "grid": {"left": 70, "right": 30, "top": 30, "bottom": 40},
                "xAxis": {"type": "category", "name": "session", "data": [],
                          "axisLabel": {"color": AXIS}, "nameTextStyle": {"color": AXIS}},
                "yAxis": {"type": "value", "scale": True, "axisLabel": {"color": AXIS},
                          "splitLine": {"lineStyle": {"color": GRID_LINE}}},
                "series": [{"type": "line", "data": [], "symbolSize": 8, "lineStyle": {"width": 2}}],
            }).classes("w-full").style("height: 320px")
            self.update_compare()

    def update_compare(self, _e=None) -> None:
        hist = storage.metric_history(get_conn(), self.metric.value, self.kind.value)
        opts = self.compare.options
        opts["xAxis"]["data"] = [f"#{h['session_id']}" for h in hist]
        opts["series"][0]["data"] = [h["value"] for h in hist]
        opts["series"][0]["name"] = self.metric.value
        opts["yAxis"]["name"] = self.metric.value
        self.compare_note.set_text("" if hist else "No data for this metric and test kind yet.")
        self.compare.update()


def history_page(session: int | None = None) -> None:
    with page_frame("History", "/history"):
        HistoryPage(session).build()
