"""ECharts option builders and data fillers for the CPU and GPU panels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from throttleid import metrics as M

MAX_POINTS = 1800
AXIS = "#94a3b8"
GRID_LINE = "rgba(148,163,184,0.18)"
SHADE = "rgba(239,68,68,0.22)"
SHADE_LIMITED = "rgba(245,158,11,0.22)"
SHADE_BENCH = "rgba(59,130,246,0.22)"  # game benchmark segment (blue, distinct from throttle shading)
FPS_COL = "Framerate (Presented) [FPS]"
# shaded bands: one empty helper series per band kind and plot carries the markArea, so the bands get
# their own (clickable) legend entries; an entry is shown only while that band has areas
BANDS = [("throttle", "Throttling", SHADE, "rgba(239,68,68,0.75)"),
         ("limited", "Power/current limited", SHADE_LIMITED, "rgba(245,158,11,0.75)"),
         ("bench", "Benchmark", SHADE_BENCH, "rgba(59,130,246,0.85)")]
X_NAME = "Run time (s)"
X_NAME_STYLE = {"nameLocation": "middle", "nameGap": 26}  # centred below the axis
BAND_NAMES = {k: name for k, name, _s, _l in BANDS}


@dataclass(frozen=True)
class SeriesSpec:
    name: str
    cols: tuple[str, ...]  # candidate column names (first with data wins)
    grid: int  # 0 = upper plot, 1 = lower plot
    axis: int  # y-axis index 0..3 (0,1 upper left/right; 2,3 lower left/right)
    color: str
    dash: str = "solid"
    step: bool = False


CPU_SERIES = [
    SeriesSpec("Effective clock [MHz]", (M.CPU_CLOCK,), 0, 0, "#3b82f6"),
    SeriesSpec("Package power [W]", (M.CPU_POWER,), 0, 1, "#f59e0b"),
    SeriesSpec("Tctl [°C]", M.CPU_TCTL, 1, 2, "#ef4444"),
    SeriesSpec("Thermal limit [%]", (M.LIMITERS["thermal"],), 1, 3, "#a855f7", "dotted"),
    SeriesSpec("STAPM [%]", (M.LIMITERS["stapm"],), 1, 3, "#22c55e", "dotted"),
]
GPU_SERIES = [
    SeriesSpec("GPU power [W]", (M.GPU_POWER,), 0, 0, "#f59e0b"),
    SeriesSpec("GPU clock [MHz]", (M.GPU_CLOCK,), 0, 1, "#3b82f6"),
    SeriesSpec("GPU temp [°C]", (M.GPU_TEMP,), 1, 2, "#ef4444"),
    SeriesSpec("Hot spot [°C]", (M.GPU_HOTSPOT,), 1, 2, "#a855f7"),
    SeriesSpec("Mem junction [°C]", (M.GPU_MEMJ,), 1, 2, "#22c55e"),
    SeriesSpec("Thermal limit flag", ("Performance Limit - Thermal [Yes/No]",), 1, 3, "#f43f5e", "dotted", True),
    SeriesSpec("Power limit flag", ("Performance Limit - Power [Yes/No]",), 1, 3, "#eab308", "dotted", True),
]
FPS_SPEC = SeriesSpec("FPS", M.FPS_COLS, 2, 4, "#14b8a6")  # filled from metrics.frame_rate (RTSS, else PresentMon)
AXIS_SPECS = [  # (grid, side, name, extra)
    (0, "left", "", {}),
    (0, "right", "", {}),
    (1, "left", "", {}),
    (1, "right", "", {}),
]


def _y_axis(idx: int, grid: int, side: str, name: str, extra: dict) -> dict:
    # unit names sit beside their own plot (rotated, centred) instead of on top of it, where they
    # read as belonging to the plot above
    return {"type": "value", "gridIndex": grid, "position": side, "name": name, "scale": True,
            "nameLocation": "middle", "nameGap": 44, "nameRotate": 90 if side == "left" else -90,
            "nameTextStyle": {"color": AXIS}, "axisLabel": {"color": AXIS},
            "axisLine": {"show": True, "lineStyle": {"color": AXIS}},
            "splitLine": {"show": side == "left", "lineStyle": {"color": GRID_LINE}}, **extra}


def build_options(series: list[SeriesSpec], axis_names: list[str], axis_extra: list[dict]) -> dict:
    """Fixed-structure options (two stacked plots sharing a zoomable x axis)."""
    out_series = []
    for i, s in enumerate(series):
        item = {"name": s.name, "type": "line", "showSymbol": False, "xAxisIndex": s.grid,
                "yAxisIndex": s.axis, "data": [], "step": "end" if s.step else False,
                "lineStyle": {"width": 1.6, "color": s.color, "type": s.dash},
                "itemStyle": {"color": s.color}, "animation": False}
        out_series.append(item)
    for grid, y_axis in ((0, 0), (1, 2)):
        out_series += band_series(grid, y_axis)
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": AXIS},
        "legend": {"top": 0, "left": 8, "right": 8, "itemGap": 8, "itemWidth": 16,
                   "data": [s.name for s in series],
                   "textStyle": {"color": AXIS, "fontSize": 11}},  # plain legend wraps instead of paging
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross", "link": [{"xAxisIndex": "all"}]}},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [{"left": 64, "right": 76, "top": 56, "height": 180},
                 {"left": 64, "right": 76, "top": 276, "height": 164}],
        "xAxis": [
            {"type": "value", "gridIndex": 0, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 1, "min": "dataMin", "max": "dataMax", "name": X_NAME, **X_NAME_STYLE,
             "nameTextStyle": {"color": AXIS}, "axisLabel": {"color": AXIS},
             "splitLine": {"show": False}},
        ],
        "yAxis": [_y_axis(i, g, side, axis_names[i], axis_extra[i]) for i, (g, side, _n, _e)
                  in enumerate(AXIS_SPECS)],
        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1], "filterMode": "none"},
                     {"type": "slider", "xAxisIndex": [0, 1], "filterMode": "none", "bottom": 6,
                      "height": 20, "textStyle": {"color": AXIS}}],
        "series": out_series,
    }


def band_series(grid: int, y_axis: int) -> list[dict]:
    return [{"name": name, "type": "line", "data": [], "xAxisIndex": grid, "yAxisIndex": y_axis,
             "silent": True, "animation": False, "itemStyle": {"color": legend_color},
             "lineStyle": {"opacity": 0}, "showSymbol": False, "band": kind,
             "markArea": {"silent": True, "itemStyle": {"color": shade}, "data": []}}
            for kind, name, shade, legend_color in BANDS]


def cpu_options() -> dict:
    return build_options(CPU_SERIES, ["MHz", "W", "°C", "%"], [{}, {}, {}, {"min": 0, "scale": False}])


def gpu_options() -> dict:
    return build_options(GPU_SERIES, ["W", "MHz", "°C", "flag"],
                         [{}, {}, {}, {"min": 0, "max": 1, "scale": False}])


def gpu_game_options() -> dict:
    """GPU options plus a third small plot (grid 2) with the PresentMon FPS."""
    o = gpu_options()
    o["grid"] = [{"left": 64, "right": 76, "top": 80, "height": 140},
                 {"left": 64, "right": 76, "top": 250, "height": 110},
                 {"left": 64, "right": 76, "top": 390, "height": 100}]
    o["xAxis"][1]["axisLabel"] = {"show": False}
    o["xAxis"][1].pop("name", None)
    o["xAxis"].append({"type": "value", "gridIndex": 2, "min": "dataMin", "max": "dataMax", "name": X_NAME, **X_NAME_STYLE,
                       "nameTextStyle": {"color": AXIS}, "axisLabel": {"color": AXIS},
                       "splitLine": {"show": False}})
    o["yAxis"].append(_y_axis(4, 2, "left", "FPS", {"min": 0, "scale": False}))
    o["dataZoom"][0]["xAxisIndex"] = [0, 1, 2]
    o["dataZoom"][1]["xAxisIndex"] = [0, 1, 2]
    s = FPS_SPEC
    o["series"].append({"name": s.name, "type": "line", "showSymbol": False, "xAxisIndex": 2,
                        "yAxisIndex": 4, "data": [], "step": False, "animation": False,
                        "lineStyle": {"width": 1.6, "color": s.color}, "itemStyle": {"color": s.color}})
    o["series"] += band_series(2, 4)
    o["legend"]["data"].append(s.name)
    return o


GPU_GAME_SERIES = GPU_SERIES + [FPS_SPEC]
CHART_HEIGHT = 510  # leaves room for the x-axis title between the plots and the zoom slider
GAME_CHART_HEIGHT = 580


def has_fps(df: pd.DataFrame) -> bool:
    return M.find_col(df, M.FPS_COLS) is not None


def segments_from_events(events: list[dict], t_end: float | None = None) -> list[list]:
    """Benchmark [start, end|None] pairs from benchmark_start / benchmark_end events."""
    segs: list[list] = []
    for e in sorted(events, key=lambda x: (x.get("t_s") or 0)):
        k = e.get("kind")
        t = float(e.get("t_s") or 0)
        if k == "benchmark_start" and not (segs and segs[-1][1] is None):
            segs.append([t, None])
        elif k == "benchmark_end" and segs and segs[-1][1] is None:
            segs[-1][1] = t
    if t_end is not None:
        for sg in segs:
            if sg[1] is None:
                sg[1] = t_end
    return segs


def decimate_mask(n: int, dropped: int, max_points: int = MAX_POINTS) -> np.ndarray:
    """Boolean mask keeping at most ~max_points rows; stable across ticks (power-of-2 stride
    on absolute row index) so existing points do not jitter as the series grows."""
    stride = 1
    while n / stride > max_points:
        stride *= 2
    mask = ((dropped + np.arange(n)) % stride) == 0
    if n:
        mask[-1] = True
    return mask


def _pairs(t: np.ndarray, v: np.ndarray) -> list[list]:
    tt = np.round(t, 1).tolist()
    vv = np.round(v, 2).tolist()
    return [[a, (None if b != b else b)] for a, b in zip(tt, vv)]


def fill(options: dict, series: list[SeriesSpec], df: pd.DataFrame, dropped: int,
         intervals: list[list], segments: list | None = None) -> None:
    """Replace series data (and throttle shading) in-place; structure is left untouched."""
    n = len(df)
    mask = decimate_mask(n, dropped)
    t = df["t_s"].to_numpy(dtype=float)[mask] if n else np.array([])
    by_name = {item["name"]: item for item in options["series"] if "band" not in item}
    for spec in series:
        item = by_name.get(spec.name)
        if item is None:
            continue
        if spec is FPS_SPEC:  # RTSS, else PresentMon; frozen PresentMon values leave a gap
            fr = M.frame_rate(df) if n else None
            item["data"] = _pairs(t, fr[mask]) if fr is not None else []
            continue
        col = M.find_col(df, spec.cols) if n else None
        item["data"] = _pairs(t, df[col].to_numpy(dtype=float)[mask]) if col else []
    # intervals: [start, end, open?] or [start, end, open?, level]; level "limited" shades amber
    areas: dict[str, list] = {"throttle": [], "limited": [], "bench": []}
    for iv in intervals:
        kind = "limited" if len(iv) > 3 and iv[3] == "limited" else "throttle"
        areas[kind].append([{"xAxis": iv[0]}, {"xAxis": iv[1]}])
    t_last = float(df["t_s"].iloc[-1]) if n else 0.0
    for sg in segments or []:  # [start, end|None]: an open segment extends to the newest sample
        end = t_last if sg[1] is None else sg[1]
        areas["bench"].append([{"xAxis": sg[0]}, {"xAxis": max(end, sg[0])}])
    for item in options["series"]:
        if "band" in item:
            item["markArea"]["data"] = areas[item["band"]]
    legend = [s.name for s in series if s.name in by_name]
    legend += [{"name": name, "icon": "rect"} for kind, name, _s, _l in BANDS if areas[kind]]
    options["legend"]["data"] = legend


# ---- Two-run comparison charts ------------------------------------------------------------------
COMPARE_CHART_HEIGHT = 560
COMPARE_GAME_CHART_HEIGHT = 630
# phase-strip categories (compare charts): same colours as the phase-breakdown bars
STRIP_BANDS = [("throttle", "Thermal limit", "rgba(239,68,68,0.75)"),
               ("power", "Power budget (STAPM)", "rgba(192,38,211,0.85)"),
               ("limited", "Power/current limited", "rgba(245,158,11,0.75)"),
               ("bench", "Benchmark", "rgba(59,130,246,0.85)")]
STRIP_SHADES = {
    "power": "rgba(192,38,211,0.85)",
    "throttle": "rgba(239,68,68,0.82)",
    "limited": "rgba(245,158,11,0.82)",
    "bench": "rgba(59,130,246,0.82)",
}
STRIP_BG = "rgba(148,163,184,0.14)"


def _lighten(hex_color: str, mix: float = 0.45) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return hex_color
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r + (255 - r) * mix))
    g = int(round(g + (255 - g) * mix))
    b = int(round(b + (255 - b) * mix))
    return f"#{r:02x}{g:02x}{b:02x}"


def _series_values(df: pd.DataFrame, spec: SeriesSpec, mask: np.ndarray) -> np.ndarray | None:
    if not len(df):
        return None
    if spec is FPS_SPEC:
        fr = M.frame_rate(df)
        return fr[mask] if fr is not None else None
    col = M.find_col(df, spec.cols)
    return df[col].to_numpy(dtype=float)[mask] if col else None


def build_compare_options(series: list[SeriesSpec], axis_names: list[str], axis_extra: list[dict],
                          label_a: str = "Run A", label_b: str = "Run B",
                          has_fps_grid: bool = False) -> dict:
    """Overlaid telemetry chart for two runs plus a 2-row synchronized phase-strip grid."""
    if has_fps_grid:
        grids = [{"left": 64, "right": 76, "top": 72, "height": 135},
                 {"left": 64, "right": 76, "top": 235, "height": 105},
                 {"left": 64, "right": 76, "top": 368, "height": 95},
                 {"left": 64, "right": 76, "top": 492, "height": 48}]
        strip_grid, strip_y_idx = 3, 5
        x_axes = [
            {"type": "value", "gridIndex": 0, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 1, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 2, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 3, "min": "dataMin", "max": "dataMax", "name": X_NAME,
             **X_NAME_STYLE, "nameTextStyle": {"color": AXIS}, "axisLabel": {"color": AXIS},
             "splitLine": {"show": False}},
        ]
        y_axes = [_y_axis(i, g, side, axis_names[i], axis_extra[i]) for i, (g, side, _n, _e)
                  in enumerate(AXIS_SPECS)]
        y_axes.append(_y_axis(4, 2, "left", "FPS", {"min": 0, "scale": False}))
        all_x = [0, 1, 2, 3]
        strip_top = 492
    else:
        grids = [{"left": 64, "right": 76, "top": 56, "height": 170},
                 {"left": 64, "right": 76, "top": 256, "height": 155},
                 {"left": 64, "right": 76, "top": 440, "height": 48}]
        strip_grid, strip_y_idx = 2, 4
        x_axes = [
            {"type": "value", "gridIndex": 0, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 1, "min": "dataMin", "max": "dataMax",
             "axisLabel": {"show": False}, "splitLine": {"show": False}},
            {"type": "value", "gridIndex": 2, "min": "dataMin", "max": "dataMax", "name": X_NAME,
             **X_NAME_STYLE, "nameTextStyle": {"color": AXIS}, "axisLabel": {"color": AXIS},
             "splitLine": {"show": False}},
        ]
        y_axes = [_y_axis(i, g, side, axis_names[i], axis_extra[i]) for i, (g, side, _n, _e)
                  in enumerate(AXIS_SPECS)]
        all_x = [0, 1, 2]
        strip_top = 440

    y_axes.append({
        "type": "value", "gridIndex": strip_grid, "position": "left", "min": 0, "max": 2,
        "axisLabel": {"show": False}, "axisTick": {"show": False},
        "axisLine": {"show": False}, "splitLine": {"show": False},
    })

    out_series: list[dict] = [
        {"name": label_a, "type": "line", "data": [], "xAxisIndex": 0, "yAxisIndex": 0,
         "silent": True, "animation": False, "showSymbol": False,
         "lineStyle": {"width": 1.6, "type": "dashed", "color": "#94a3b8"},
         "itemStyle": {"color": "#94a3b8"}, "run_toggle": "a"},
        {"name": label_b, "type": "line", "data": [], "xAxisIndex": 0, "yAxisIndex": 0,
         "silent": True, "animation": False, "showSymbol": False,
         "lineStyle": {"width": 2.2, "type": "solid", "color": "#e2e8f0"},
         "itemStyle": {"color": "#e2e8f0"}, "run_toggle": "b"},
    ]

    for s in series:
        col_a = _lighten(s.color, 0.45)
        out_series.append({
            "name": f"{label_a} · {s.name}", "type": "line", "showSymbol": False,
            "xAxisIndex": s.grid, "yAxisIndex": s.axis, "data": [],
            "step": "end" if s.step else False, "animation": False, "legendHoverLink": False,
            "lineStyle": {"width": 1.4, "color": col_a, "type": "dashed"},
            "itemStyle": {"color": col_a}, "run": "a", "spec_name": s.name,
        })
        out_series.append({
            "name": f"{label_b} · {s.name}", "type": "line", "showSymbol": False,
            "xAxisIndex": s.grid, "yAxisIndex": s.axis, "data": [],
            "step": "end" if s.step else False, "animation": False, "legendHoverLink": False,
            "lineStyle": {"width": 2.0, "color": s.color, "type": s.dash},
            "itemStyle": {"color": s.color}, "run": "b", "spec_name": s.name,
        })

    # no shading on the plots themselves: it could show only one run, the phase strip shows both
    out_series.append({
        "name": "_strip_bg", "type": "line", "data": [], "xAxisIndex": strip_grid, "yAxisIndex": strip_y_idx,
        "silent": True, "animation": False, "showSymbol": False, "lineStyle": {"opacity": 0},
        "strip_bg": True, "markArea": {"silent": True, "itemStyle": {"color": STRIP_BG}, "data": []},
    })
    for kind, name, legend_color in STRIP_BANDS:
        out_series.append({
            "name": name, "type": "line", "data": [], "xAxisIndex": strip_grid, "yAxisIndex": strip_y_idx,
            "silent": True, "animation": False, "itemStyle": {"color": legend_color},
            "lineStyle": {"opacity": 0}, "showSymbol": False, "band": kind, "strip": True,
            "markArea": {"silent": True, "itemStyle": {"color": STRIP_SHADES[kind]}, "data": []},
        })

    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": AXIS},
        "legend": {"top": 0, "left": 8, "right": 8, "itemGap": 8, "itemWidth": 16,
                   "data": [label_a, label_b], "textStyle": {"color": AXIS, "fontSize": 11}},
        # axisPointer deliberately not linked: the tooltip lists only the hovered plot's series
        # (dataZoom stays linked across all plots)
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "grid": grids,
        "xAxis": x_axes,
        "yAxis": y_axes,
        "dataZoom": [{"type": "inside", "xAxisIndex": all_x, "filterMode": "none"},
                     {"type": "slider", "xAxisIndex": all_x, "filterMode": "none", "bottom": 6,
                      "height": 20, "textStyle": {"color": AXIS}}],
        "graphic": [
            {"type": "text", "left": 8, "top": strip_top + 6,
             "style": {"text": label_a, "fill": AXIS, "fontSize": 10}},
            {"type": "text", "left": 8, "top": strip_top + 28,
             "style": {"text": label_b, "fill": "#e2e8f0", "fontSize": 10, "fontWeight": "bold"}},
        ],
        "series": out_series,
    }


def _merge(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _subtract(ivs: list[tuple[float, float]], cut: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Parts of ``ivs`` not covered by ``cut`` (both merged and sorted)."""
    out = []
    for s, e in ivs:
        cur = s
        for cs, ce in cut:
            if ce <= cur or cs >= e:
                continue
            if cs > cur:
                out.append((cur, cs))
            cur = max(cur, ce)
        if cur < e:
            out.append((cur, e))
    return out


def fill_compare(options: dict, series: list[SeriesSpec],
                 df_a: pd.DataFrame | None, ivs_a: list[list], segs_a: list | None,
                 df_b: pd.DataFrame | None, ivs_b: list[list], segs_b: list | None,
                 offset_a: float = 0.0, offset_b: float = 0.0) -> None:
    """Populate overlaid Run A / Run B series and the 2-row phase strip."""
    def prep(df: pd.DataFrame | None, offset: float):
        if df is None or not len(df):
            return None, np.array([]), np.array([], dtype=bool), 0.0, 0.0
        n = len(df)
        mask = decimate_mask(n, 0)
        t_all = df["t_s"].to_numpy(dtype=float) - offset
        return df, t_all[mask], mask, float(t_all[0]), float(t_all[-1])

    pa = prep(df_a, offset_a)
    pb = prep(df_b, offset_b)

    by_spec = {s.name: s for s in series}
    for item in options["series"]:
        run = item.get("run")
        if run not in ("a", "b"):
            continue
        spec = by_spec.get(item.get("spec_name", ""))
        df, t, mask, _t0, _t1 = pa if run == "a" else pb
        if spec is None or df is None:
            item["data"] = []
            continue
        vals = _series_values(df, spec, mask)
        item["data"] = _pairs(t, vals) if vals is not None else []

    def collect_areas(ivs: list[list], segs: list | None, t_last: float, offset: float) -> dict[str, list]:
        """Non-overlapping areas per category: thermal > power budget (STAPM) > limited. Overlapping
        translucent areas would otherwise blend into extra shades."""
        raw: dict[str, list] = {"throttle": [], "power": [], "limited": []}
        for iv in ivs or []:
            level = iv[3] if len(iv) > 3 else "throttle"
            kind = str(iv[4]) if len(iv) > 4 else ""
            cat = "limited" if level == "limited" else ("power" if kind and not kind.endswith("_thermal")
                                                         else "throttle")
            raw[cat].append((float(iv[0]) - offset, float(iv[1]) - offset))
        out: dict[str, list] = {}
        taken: list[tuple[float, float]] = []
        for cat in ("throttle", "power", "limited"):
            out[cat] = _subtract(_merge(raw[cat]), taken)
            taken = _merge(taken + out[cat])
        out["bench"] = []
        for sg in segs or []:
            end = t_last if sg[1] is None else float(sg[1]) - offset
            s0 = float(sg[0]) - offset
            out["bench"].append((s0, max(end, s0)))
        return out

    ar_a = collect_areas(ivs_a, segs_a, pa[4], offset_a)
    ar_b = collect_areas(ivs_b, segs_b, pb[4], offset_b)

    for item in options["series"]:
        if item.get("strip_bg"):
            bg = []
            if pa[0] is not None:
                bg.append([{"xAxis": pa[3], "yAxis": 1.08}, {"xAxis": pa[4], "yAxis": 1.92}])
            if pb[0] is not None:
                bg.append([{"xAxis": pb[3], "yAxis": 0.08}, {"xAxis": pb[4], "yAxis": 0.92}])
            item["markArea"]["data"] = bg
        elif item.get("band") and item.get("strip"):
            k = item["band"]
            # each lane: benchmark as a thin bar at the bottom, throttling/limited above it, so the
            # translucent colours never overlap (overlaps mixed into extra shades)
            (a_lo, a_hi), (b_lo, b_hi) = ((1.08, 1.30), (0.08, 0.30)) if k == "bench" else ((1.34, 1.92), (0.34, 0.92))
            lane_data = [[{"xAxis": s, "yAxis": a_lo}, {"xAxis": e, "yAxis": a_hi}] for s, e in ar_a[k]]
            lane_data += [[{"xAxis": s, "yAxis": b_lo}, {"xAxis": e, "yAxis": b_hi}] for s, e in ar_b[k]]
            item["markArea"]["data"] = lane_data

    # every x axis gets the same explicit range: the phase-strip grid has no line data of its own, so
    # with "dataMin"/"dataMax" it had no extent and its mark areas (and the axis labels) vanished
    starts = [p[3] for p in (pa, pb) if p[0] is not None]
    ends = [p[4] for p in (pa, pb) if p[0] is not None]
    for ax in options["xAxis"]:
        if starts:
            ax["min"], ax["max"] = min(starts), max(ends)

    # legend: one entry per run (toggles all of that run's lines) plus the bands that occur
    run_toggles = [item["name"] for item in options["series"] if item.get("run_toggle")]
    active_bands = {k for k in ("throttle", "power", "limited", "bench") if ar_a[k] or ar_b[k]}
    legend = run_toggles + [{"name": name, "icon": "rect"} for kind, name, _l in STRIP_BANDS if kind in active_bands]
    options["legend"]["data"] = legend


def attach_run_legend_toggle(chart, label_a: str, label_b: str) -> None:
    """When clicking Run A or Run B in the legend, toggle all series belonging to that run."""
    def on_select(e) -> None:
        args = e.args or {}
        name = args.get("name")
        if name not in (label_a, label_b):
            return
        sel = dict(args.get("selected") or {})
        state = bool(sel.get(name, True))
        prefix = f"{name} · "
        for item in chart.options["series"]:
            sn = item.get("name", "")
            if sn.startswith(prefix):
                sel[sn] = state
        chart.options["legend"]["selected"] = sel
        chart.update()

    # NiceGUI re-emits ECharts events with a "chart:" prefix
    chart.on("chart:legendselectchanged", on_select)
