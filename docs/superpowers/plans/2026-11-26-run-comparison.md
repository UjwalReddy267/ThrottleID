# Two-Run Thermal Comparison Implementation Plan

> Steps use checkbox (`- [ ]`) syntax for tracking. Implement task by task; each task ends with its checks passing.

**Goal:** Add a side-by-side two-run comparison feature (`/compare/{id_a}/{id_b}`, launched from `/history`) that evaluates whether thermal performance improved across benchmarks and visualizes throttling/limiting phases via synchronized 2-row swimlanes on overlaid telemetry charts.

**Architecture:** Add a few missing sustained thermal/fan metrics in `throttleid/metrics.py`, build a pure-Python comparison engine in `throttleid/compare.py` that pairs tests and scores metric deltas between two `SessionReport`s (limit-aware: a chip pinned at a thermal limit is judged on performance at that limit, not on temperature), add overlaid ECharts builders with a 2-row phase strip in `throttleid/ui/charts.py` (reusing the existing `BANDS` / `band_series` machinery), and wire up the NiceGUI `/compare/{id_a}/{id_b}` page (`throttleid/ui/compare.py`) plus a "Compare selected" action in `throttleid/ui/history.py`.

**Architecture Diagram:**

```mermaid
flowchart TD
    H["/history (ui/history.py)"] -->|"Select 2 sessions -> Compare"| R["/compare/{id_a}/{id_b} (live_app.py)"]
    R -->|"io_bound, once per page load"| C["throttleid/compare.py"]
    C -->|"analyse_session(id_a), analyse_session(id_b)"| REP["throttleid/report.py"]
    REP -->|"reads CSVs + SQLite"| M["throttleid/metrics.py"]
    R -->|"render verdicts, breakdown bars, delta tables"| UI["throttleid/ui/compare.py"]
    UI -->|"build_compare_options + fill_compare"| CH["throttleid/ui/charts.py"]
```

**Tech Stack:** Python 3.14 (`venv/`), NiceGUI + Apache ECharts, pandas, numpy, SQLite (`throttleid/storage.py`).

## Global Constraints

- Always use `./venv/Scripts/python.exe` to run Python scripts and tests (never system Python).
- Tests in this repository are plain-assert scripts in `tests/` (no `pytest`), executed with `./venv/Scripts/python.exe tests/check_<name>.py`.
- Keep all existing `metrics.py` / `report.py` / `charts.py` signatures backwards-compatible so existing tests (`check_metrics.py`, `check_report.py`, `check_game.py`, `check_game_ui.py`, `check_session.py`) continue to pass. New parameters get defaults (e.g. `feed.py` keeps calling `compute_gpu_metrics(df)`).
- **Do not track or score PROCHOT / HTC** (standing project decision). No metrics, findings or deltas for them.
- Tests never write to the real `data/` directory. Reading the real DB is allowed only as a smoke test, never for outcome assertions.
- Do not use raw JS function strings in ECharts options for NiceGUI; use pure JSON-serializable option dicts (`markArea` with explicit `yAxis` bounds for the 2-row phase strip).
- Reuse existing helpers instead of re-deriving: `report.hot_delta(df)` for the GPU hot-spot delta, `metrics.loaded_mask` for load windows, `charts.BANDS` / `charts.band_series` for shading, `tests.score` (SQLite) for the Cinebench score, `ui.run_report._lazy_expansion` for lazy panels.

---

### Task 1: Add Sustained Thermal and Fan Metrics

**Files:**
- Modify: `throttleid/metrics.py` (`compute_cpu_metrics`, `compute_gpu_metrics`, `compute_game_metrics`)
- Modify: `throttleid/report.py` (pass `ambient_c` to `compute_gpu_metrics` where GPU metrics are recomputed)
- Test: `tests/check_compare.py`

**Interfaces:**
- Consumes: `compute_cpu_metrics(df, ambient_c=None)`, `compute_gpu_metrics(df)`, `report.hot_delta(df)`.
- Produces:
  - `cpu_metrics` keys: `tctl_sustained_c`, `tctl_delta_ambient_c`, `cpu_fan_sustained_rpm`, `cpu_thermal_limit_pct` (share of loaded samples with `Thermal Limit [%]` >= 98).
  - `gpu_metrics` keys: `gpu_temp_sustained_c`, `gpu_hotspot_sustained_c`, `gpu_hotspot_delta_c`, `gpu_fan_sustained_rpm`, `gpu_thermal_resistance_c_per_w`.
  - Signature `compute_gpu_metrics(df, ambient_c: float | None = None)`.

- [ ] **Step 1: Write the failing test in `tests/check_compare.py`**

Build test frames from the metrics constants (not string literals), so a renamed column breaks loudly:

```python
"""Checks for thermal comparison metrics, engine, and chart options.
Run: ./venv/Scripts/python.exe tests/check_compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import metrics as M  # noqa: E402

DEG = M.DEG


def _make_df(n: int = 60, tctl: float = 85.0, cpu_w: float = 65.0, cpu_mhz: float = 4200.0,
             thermal_pct: float = 85.0, gpu_temp: float = 72.0, gpu_hot: float = 84.0,
             gpu_w: float = 120.0, gpu_mhz: float = 2100.0, gpu_thermal: float = 0.0) -> pd.DataFrame:
    full = lambda v: np.full(n, float(v))  # noqa: E731
    return pd.DataFrame({
        "t_s": np.arange(n, dtype=float),
        M.CPU_POWER: full(cpu_w),
        M.CPU_CLOCK: full(cpu_mhz),
        M.CPU_TCTL[0]: full(tctl),
        M.LIMITERS["thermal"]: full(thermal_pct),
        M.CPU_FAN: full(3100),
        M.GPU_POWER: full(gpu_w),
        M.GPU_CLOCK: full(gpu_mhz),
        M.GPU_TEMP: full(gpu_temp),
        M.GPU_HOTSPOT: full(gpu_hot),
        M.GPU_FAN: full(2800),
        M.GPU_PERF_THERMAL: full(gpu_thermal),
    })


def check_extra_metrics() -> None:
    df = _make_df(tctl=85.0, cpu_w=65.0, gpu_temp=72.0, gpu_hot=86.0, gpu_w=120.0)
    cm = M.compute_cpu_metrics(df, ambient_c=25.0)
    assert abs(cm["tctl_sustained_c"][0] - 85.0) < 1e-6
    assert abs(cm["tctl_delta_ambient_c"][0] - 60.0) < 1e-6
    assert abs(cm["cpu_fan_sustained_rpm"][0] - 3100.0) < 1e-6
    assert abs(cm["cpu_thermal_limit_pct"][0] - 0.0) < 1e-6
    assert "htc_throttle_pct" not in cm and "prochot_cpu_pct" not in cm  # not tracked by design

    pinned = M.compute_cpu_metrics(_make_df(tctl=100.0, thermal_pct=100.0), ambient_c=25.0)
    assert pinned["cpu_thermal_limit_pct"][0] > 99.0

    gm = M.compute_gpu_metrics(df, ambient_c=25.0)
    assert abs(gm["gpu_temp_sustained_c"][0] - 72.0) < 1e-6
    assert abs(gm["gpu_hotspot_sustained_c"][0] - 86.0) < 1e-6
    assert abs(gm["gpu_hotspot_delta_c"][0] - 14.0) < 1e-6
    assert abs(gm["gpu_fan_sustained_rpm"][0] - 2800.0) < 1e-6
    assert abs(gm["gpu_thermal_resistance_c_per_w"][0] - ((72.0 - 25.0) / 120.0)) < 1e-6
    # GPU pinned on its thermal limit: no thermal resistance (temperature is the controlled variable)
    gm_pinned = M.compute_gpu_metrics(_make_df(gpu_thermal=1.0), ambient_c=25.0)
    assert "gpu_thermal_resistance_c_per_w" not in gm_pinned
    assert "gpu_thermal_resistance_c_per_w" not in M.compute_gpu_metrics(df)  # no ambient -> none


if __name__ == "__main__":
    check_extra_metrics()
    print("OK")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/Scripts/python.exe tests/check_compare.py`
Expected: `KeyError: 'tctl_sustained_c'`

- [ ] **Step 3: Implement**

Note `sus` from `_load_ctx` is an index array (last 50% of loaded samples), `mask` is boolean.

Inside `compute_cpu_metrics` (next to `tctl_max_c` and `cpu_fan_max_rpm`):

```python
    if tctl is not None:
        sus_t = _nanmed(tctl[sus])
        _put(out, "tctl_sustained_c", sus_t, f"{DEG}C")
        if ambient_c is not None and sus_t is not None:
            _put(out, "tctl_delta_ambient_c", sus_t - ambient_c, f"{DEG}C")
    if thermal is not None and mask.any():
        _put(out, "cpu_thermal_limit_pct", 100.0 * np.count_nonzero(thermal[mask] >= 98.0) / int(mask.sum()), "%")
    if fan is not None:
        _put(out, "cpu_fan_sustained_rpm", _nanmed(fan[sus]), "RPM")
```

`compute_gpu_metrics(df, ambient_c=None)`:

```python
    gtemp = _arr(df, GPU_TEMP) if find_col(df, GPU_TEMP) else None
    ghot = _arr(df, GPU_HOTSPOT) if find_col(df, GPU_HOTSPOT) else None
    if gtemp is not None:
        sus_gt = _nanmed(gtemp[sus])
        _put(out, "gpu_temp_sustained_c", sus_gt, f"{DEG}C")
        th_col = find_col(df, GPU_PERF_THERMAL)
        th_share = np.count_nonzero(_flag(_arr(df, th_col))[mask]) / int(mask.sum()) if th_col else 0.0
        if ambient_c is not None and sus_gt is not None and sus_p and th_share < 0.5:
            _put(out, "gpu_thermal_resistance_c_per_w", (sus_gt - ambient_c) / sus_p, f"{DEG}C/W")
    if ghot is not None:
        _put(out, "gpu_hotspot_sustained_c", _nanmed(ghot[sus]), f"{DEG}C")
    # same definition as report.hot_delta (median under load); move hot_delta into metrics.py and
    # have report.hot_delta call it, so the finding and the metric can never disagree
    _put(out, "gpu_hotspot_delta_c", hot_delta(df), f"{DEG}C")
    gfan = _arr(df, GPU_FAN) if find_col(df, GPU_FAN) else None
    if gfan is not None:
        _put(out, "gpu_fan_sustained_rpm", _nanmed(gfan[sus]), "RPM")
```

`GPU_PERF_THERMAL` is defined lower in `metrics.py` (line ~710); move it up next to the other GPU column constants.
In `compute_game_metrics`: `out.update(compute_gpu_metrics(sub, ambient_c))`. In `report.py`, pass `ambient` wherever `compute_gpu_metrics` is called.

**Known limitation:** the History "Metric trend" chart reads the stored `metrics` table, so the new keys appear there only for sessions recorded after this change. The compare page is unaffected (it recomputes from CSVs). No backfill in this plan.

- [ ] **Step 4: Run checks**

Run: `./venv/Scripts/python.exe tests/check_compare.py; ./venv/Scripts/python.exe tests/check_metrics.py; ./venv/Scripts/python.exe tests/check_report.py`
Expected: all exit 0.

---

### Task 2: Pure-Python Comparison Engine (`throttleid/compare.py`)

**Files:**
- Create: `throttleid/compare.py`
- Test: `tests/check_compare.py`

**Interfaces:**
- Consumes: `report.analyse_session(conn, session_id, data_dir)` -> `SessionReport` (`TestReport`, `Interval`, `extra`).
- Produces: `compare_sessions(conn, id_a, id_b, data_dir=DATA_DIR) -> SessionComparison` and `compare_reports(rep_a, rep_b) -> SessionComparison`.

**Data model:**
- `MetricDelta(key, label, a, b, unit, delta, pct, outcome, note)`; `outcome` in `improved | regressed | unchanged | neutral | not_comparable`, `note` explains `not_comparable` (e.g. "PresentMon frozen 90% in run A").
- `PhaseBreakdown(throttle_pct, limited_pct, free_pct)` — one per domain.
- `TestComparison(kind, label, occurrence, test_a, test_b, breakdown: dict[domain, (PhaseBreakdown | None, PhaseBreakdown | None)], deltas, verdict_a, verdict_b, regime: dict[domain, str])`; `test_a` / `test_b` may be `None` ("only in run A/B").
- `SessionComparison(session_a, session_b, tests, overall_outcome, domain_outcomes, headline, context_warnings)`.

- [ ] **Step 1: Add failing engine tests to `tests/check_compare.py`**

Synthetic reports only for outcome assertions. Helper `_tr(id, kind, df, timeline, label=None, extra=None, ambient=25.0)` builds a `TestReport` with `cpu_metrics`/`gpu_metrics` computed from `df`.

```python
def check_compare_reports() -> None:
    from throttleid import compare as C, report as R

    # 1) not limit-pinned: lower temperature at higher power is an improvement
    a = _tr(1, "prime95", _make_df(tctl=92.0, cpu_w=55.0), [R.Interval("cpu", "cpu_thermal", "throttle", 10.0, 40.0)])
    b = _tr(2, "prime95", _make_df(tctl=82.0, cpu_w=68.0), [R.Interval("cpu", "cpu_power", "limited", 10.0, 40.0)])
    cmp = C.compare_reports(_sr(1, [a]), _sr(2, [b]))
    assert cmp.overall_outcome == "improved"
    tc = cmp.tests[0]
    ba, bb = tc.breakdown["cpu"]
    assert ba.throttle_pct > bb.throttle_pct
    assert tc.breakdown["gpu"] == (None, None) or tc.breakdown["gpu"][0].throttle_pct == 0.0
    assert {d.key: d for d in tc.deltas}["sustained_power_w"].outcome == "improved"

    # 2) both pinned at TjMax (the real repaste case): same temperature, more W/MHz -> improved,
    #    temperature delta must be "neutral", not "unchanged"-drives-the-verdict
    a = _tr(1, "cinebench", _make_df(tctl=100.2, thermal_pct=100.0, cpu_w=64.0, cpu_mhz=4148.0), [])
    b = _tr(2, "cinebench", _make_df(tctl=100.2, thermal_pct=100.0, cpu_w=83.0, cpu_mhz=4376.0), [])
    cmp = C.compare_reports(_sr(1, [a]), _sr(2, [b]))
    tc = cmp.tests[0]
    assert tc.regime["cpu"] == "at_limit"
    by = {d.key: d for d in tc.deltas}
    assert by["tctl_sustained_c"].outcome == "neutral"
    assert by["sustained_power_w"].outcome == "improved"
    assert cmp.overall_outcome == "improved"

    # 3) frozen PresentMon in one run -> FPS "not_comparable", never "regressed"
    ga = _tr(1, "game", _make_df(), [], label="RDR2",
             extra={"bench_detected": True, "analysed_from_s": 0.0, "analysed_to_s": 59.0})
    gb = _tr(2, "game", _make_df(), [], label="RDR2",
             extra={"bench_detected": True, "analysed_from_s": 0.0, "analysed_to_s": 59.0})
    ga.gpu_metrics.update({"fps_avg": (526.5, "FPS"), "fps_frozen_pct": (90.5, "%")})
    gb.gpu_metrics.update({"fps_avg": (113.1, "FPS"), "fps_frozen_pct": (0.0, "%"), "fps_rtss_pct": (100.0, "%")})
    cmp = C.compare_reports(_sr(1, [ga]), _sr(2, [gb]))
    fps = {d.key: d for d in cmp.tests[0].deltas}["fps_avg"]
    assert fps.outcome == "not_comparable" and "frozen" in fps.note

    # 4) pairing: repeated games pair by occurrence; unmatched tests are kept
    a1, a2 = _tr(1, "game", _make_df(), [], label="CP"), _tr(2, "game", _make_df(), [], label="CP")
    b1 = _tr(3, "game", _make_df(), [], label="CP")
    bf = _tr(4, "furmark", _make_df(), [])
    cmp = C.compare_reports(_sr(1, [a1, a2]), _sr(2, [b1, bf]))
    pairs = [(t.kind, t.occurrence, t.test_a is not None, t.test_b is not None) for t in cmp.tests]
    assert ("game", 0, True, True) in pairs and ("game", 1, True, False) in pairs
    assert ("furmark", 0, False, True) in pairs

    # 5) context warnings
    w = C.context_warnings({"power_plan": "Balanced", "on_ac": 1, "ambient_c": 22.0, "notes": "tests=idle,cinebench"},
                           {"power_plan": "Performance", "on_ac": 1, "ambient_c": 27.0, "notes": "tests=idle,cinebench,game"})
    assert len(w) == 3  # power plan, ambient, test set


def check_real_sessions() -> None:
    """Smoke test only (real DB, read-only): runs end to end, no outcome assertions."""
    from throttleid import compare as C, storage
    db = ROOT / "data" / "throttleid.db"
    if not db.exists():
        return
    conn = storage.connect(db)
    try:
        sids = sorted(r["id"] for r in storage.list_sessions(conn))
        if len(sids) >= 2:
            cmp = C.compare_sessions(conn, sids[0], sids[-1], ROOT / "data")
            assert cmp.tests and cmp.overall_outcome in {"improved", "regressed", "mixed", "unchanged"}
    finally:
        conn.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/Scripts/python.exe tests/check_compare.py`
Expected: `ImportError: cannot import name 'compare' from 'throttleid'`

- [ ] **Step 3: Implement `throttleid/compare.py`**

1. **`METRIC_META: dict[str, tuple[str, str, float]]`** — key -> `(label, direction, deadband)`; `direction` in `lower_better | higher_better | neutral`; deadband is the absolute change treated as noise (e.g. 1.0 °C for temps, 2% of A for power/clock via a `("pct", 2.0)` form, 5% for FPS). Covers CPU, GPU, game, idle, cooldown metrics and `cinebench_score` (from `test["score"]`, already stored in `tests.score`). No HTC/PROCHOT keys.
2. **Regime per test and domain (limit-aware scoring):**
   - CPU `at_limit` when `cpu_thermal_limit_pct` >= 50 in **both** runs; GPU `at_limit` when `gpu_limit_share_thermal_pct` >= 50 in both; otherwise `free`.
   - `at_limit`: temperature metrics (`tctl_sustained_c`, `tctl_max_c`, `gpu_temp_sustained_c`, `gpu_hotspot_sustained_c`) become `neutral` (shown, not scored). Scored instead: `watts_at_tjmax_w`, `sustained_power_w`, `sustained_clock_mhz`, `gpu_sustained_power_w`, `gpu_sustained_clock_mhz`, and time on thermal limit (`cpu_thermal_limit_pct`, `gpu_limit_share_thermal_pct`, lower better).
   - `free`: temperatures and thermal resistance are scored. Power is `higher_better` **only** when temperature did not rise beyond its deadband; otherwise power is `neutral` with note "higher power at higher temperature (power mode?)".
   - Mixed regimes (one run at limit, one free): the run that left the limit at equal or higher power is an improvement; score time-on-limit and power/clock, temps neutral.
3. **FPS validity gate (game tests):** FPS keys (`fps_avg`, `fps_1pct_low`, `frametime_p99_ms`) are `not_comparable` with a note when, in either run, `fps_frozen_pct` > 20, both `fps_rtss_pct` and valid PresentMon data are missing, or `extra["bench_detected"]` is false. Always add a caveat note on valid FPS deltas: "scene/settings may differ; use the game's built-in benchmark for exact FPS".
4. **`_phase_breakdown(tr, domain) -> PhaseBreakdown | None`:** only intervals with `iv.domain == domain`; denominator is loaded time (`metrics.loaded_mask` on the domain's power column), and for game tests the window `extra["analysed_from_s"]..["analysed_to_s"]`. Merge overlapping intervals per level, and count time that is both throttle and limited as throttle. `None` when the domain is not loaded in that test (e.g. GPU during Cinebench).
5. **`_pair_tests(tests_a, tests_b)`:** key `(kind, label or "", occurrence)` where `occurrence` counts repeats of the same `(kind, label)` within a session. Cooldowns pair by the key of the load test they follow. Unmatched tests produce a `TestComparison` with one side `None` ("only in run A/B"), ordered as in run B (fallback run A).
6. **`_score_overall(tests)`:** per domain, count scored `improved` vs `regressed` deltas on the headline keys plus verdict transitions (`throttle -> limited/ok` = improvement, reverse = regression). Domain outcome: all one way -> that way; both present -> `mixed`; none -> `unchanged`. Overall = combine CPU and GPU the same way. `headline` = up to 6 most significant scored deltas (largest |pct| beyond deadband), preferring `watts_at_tjmax_w`, sustained clock/power, time on thermal limit, `gpu_hotspot_delta_c`, `cooldown_tau_s`.
7. **`context_warnings(sess_a, sess_b)`:** different `power_plan`; different `on_ac`; `abs(ambient_a - ambient_b) > 1.5` (or ambient missing in one run); different planned test set (from `notes` `tests=...`). (GPU enforced power limit / laptop power mode is not stored yet; record it in session notes later to warn on it too.)
8. **`compare_sessions`** calls `analyse_session` for both ids (the expensive part: rereads all CSVs) and then `compare_reports`. Callers compute it once per page load.

- [ ] **Step 4: Run `check_compare.py`**

Run: `./venv/Scripts/python.exe tests/check_compare.py`
Expected: `OK`.

---

### Task 3: Overlaid Telemetry Charts with 2-Row Phase Strip (`throttleid/ui/charts.py`)

**Files:**
- Modify: `throttleid/ui/charts.py`
- Test: `tests/check_compare.py`

**Interfaces:**
- Consumes: `CPU_SERIES`, `GPU_SERIES`, `GPU_GAME_SERIES`, `SeriesSpec`, `BANDS`, `band_series`, `decimate_mask`, `_pairs`, `X_NAME`, `X_NAME_STYLE`.
- Produces: `COMPARE_CHART_HEIGHT`, `COMPARE_GAME_CHART_HEIGHT`, `build_compare_options(series, axis_names, axis_extra, label_a="Run A", label_b="Run B", has_fps_grid=False) -> dict`, `fill_compare(options, series, df_a, ivs_a, segs_a, df_b, ivs_b, segs_b, offset_a=0.0, offset_b=0.0) -> None`.

- [ ] **Step 1: Write failing chart tests**

```python
def check_compare_charts() -> None:
    from throttleid.ui import charts
    df_a, df_b = _make_df(n=40, tctl=90.0), _make_df(n=40, tctl=80.0)
    opts = charts.build_compare_options(
        charts.CPU_SERIES, ["MHz", "W", f"{DEG}C", "%"],
        [{}, {}, {}, {"min": 0, "scale": False}], label_a="Run #1", label_b="Run #2")
    ivs_a = [[5.0, 25.0, False, "throttle"]]
    ivs_b = [[10.0, 30.0, False, "limited"]]
    charts.fill_compare(opts, charts.CPU_SERIES, df_a, ivs_a, None, df_b, ivs_b, None)

    names = [s["name"] for s in opts["series"]]
    assert "Run #1 · Tctl [°C]" in names and "Run #2 · Tctl [°C]" in names
    # legend toggles a whole run at once: series of one run share the run label as legend group
    assert {"Run #1", "Run #2"} <= set(opts["legend"]["data"])
    # phase strip reuses the existing band helper series (key "band")
    strip = [s for s in opts["series"] if s.get("band") and s.get("strip")]
    by = {s["band"]: s["markArea"]["data"] for s in strip}
    assert len(by["throttle"]) == 1 and len(by["limited"]) == 1
    (a0, a1), = by["throttle"]
    assert a0["yAxis"] == 1.08 and a1["yAxis"] == 1.92      # run A lane (top)
    (b0, b1), = by["limited"]
    assert b0["yAxis"] == 0.08 and b1["yAxis"] == 0.92      # run B lane (bottom)
    # alignment offset shifts run A's x values (game tests aligned on benchmark start)
    opts2 = charts.build_compare_options(charts.CPU_SERIES, ["MHz", "W", f"{DEG}C", "%"],
                                         [{}, {}, {}, {}], label_a="A", label_b="B")
    charts.fill_compare(opts2, charts.CPU_SERIES, df_a, [], None, df_b, [], None, offset_a=9.0)
    first_a = next(s for s in opts2["series"] if s["name"].startswith("A · "))["data"][0][0]
    assert first_a == -9.0
```

- [ ] **Step 2: Run test to verify it fails**

Expected: `AttributeError: module 'throttleid.ui.charts' has no attribute 'build_compare_options'`

- [ ] **Step 3: Implement**

- `COMPARE_CHART_HEIGHT = 570`, `COMPARE_GAME_CHART_HEIGHT = 640`.
- `build_compare_options(...)`:
  - Grids: 0 Clock/Power (`top: 56, height: 170`), 1 Temps/Limiters (`top: 256, height: 155`), optional FPS grid (`height: 95`), last = phase strip (`height: 44`). Same `left`/`right: 76` margins and `_y_axis` naming as the existing charts; `X_NAME` / `X_NAME_STYLE` on the bottom axis only.
  - Phase strip y-axis: `min: 0, max: 2`, no split lines, axis labels replaced by two small `graphic` text labels ("Run A" / "Run B") at the lane centres (no JS formatter).
  - Per `SeriesSpec`: two line series `f"{label_a} · {s.name}"` and `f"{label_b} · {s.name}"`. Run A uses the spec colour lightened (mix ~45% towards the background) with `width 1.4`; run B the full colour, `width 2.0`. (Dash patterns are unreadable on dense 1 Hz data, so colour lightness is the main cue; keep `type: "dashed"` for A as a secondary cue only if it reads well in the browser check.)
  - Legend: two entries `label_a`, `label_b` (empty helper series carrying the run label) plus the band entries; clicking a run entry toggles all of that run's series (implemented by giving each line series `legendHoverLink: false` and mapping via ECharts `legend.selected` on the run's series names, updated in Python on the legend's `selectchanged` event; no JS strings).
  - Shading: reuse `band_series(grid, y_axis)` for the per-plot bands of **run B** (current run); add strip helper series (`"band": kind, "strip": True`) for throttle / limited / bench on the strip grid, plus a faint full-width background `markArea` per lane so unthrottled time reads as "free".
  - Link all `xAxisIndex` in `dataZoom` and `axisPointer`.
- `fill_compare(...)`:
  - Decimate each frame independently with `decimate_mask(len(df), 0)`; x = `t_s - offset`.
  - Fill both runs' lines; fill strip `markArea` data for both runs (A lane `1.08..1.92`, B lane `0.08..0.92`), applying the same offsets; update `legend.data` to include only bands that occur (same rule as `fill()`).

- [ ] **Step 4: Run `check_compare.py` and `check_game_ui.py`**

Expected: `OK`; existing chart checks unchanged.

---

### Task 4: Comparison Page (`/compare/{id_a}/{id_b}`) & History Integration

**Files:**
- Create: `throttleid/ui/compare.py`
- Modify: `throttleid/ui/history.py`
- Modify: `live_app.py`
- Test: `tests/check_compare.py` (route smoke test), browser check

**Interfaces:**
- Consumes: `compare.compare_sessions`, `charts.build_compare_options`, `charts.fill_compare`, `run_report._lazy_expansion`.
- Produces: `compare_page(id_a, id_b)` async NiceGUI page, `/compare/{id_a}/{id_b}` route, "Compare selected" button on `/history`.

- [ ] **Step 1: Create `throttleid/ui/compare.py`**

`compare_page(id_a, id_b)` inside `page_frame(f"Compare #{id_a} vs #{id_b}", "/history")`:
- Validate: both sessions exist, are not the running session (`common.running_session_id()`), and `id_a != id_b`; otherwise show a message and a link back to History.
- Compute `compare.compare_sessions(...)` **once** in `run.io_bound` with the same spinner pattern as `ui/run_report.py`; keep the result (including both `SessionReport`s and their dataframes) on the page object so lazy panels never recompute.
- **Header:** run A / run B chips (`started_at`, `power_plan`, `ambient_c`, `on_ac`), "Swap A / B" (navigates to `/compare/{id_b}/{id_a}`), links to each run's `/run/{id}` report, "Back to History".
- **Context banner** (amber) when `context_warnings` is non-empty.
- **Overall verdict card:** colour by outcome (green improved, red regressed, amber mixed, slate unchanged), CPU and GPU domain outcomes with verdict transitions (`CPU: THROTTLING → LIMITED`), and up to 6 headline delta cards.
- **Per-test panels** (order from the engine; unmatched tests shown greyed as "only in run A/B"):
  - Regime note per domain when `at_limit`: "Both runs at the thermal limit: judged on power/clock at the limit, temperatures shown for reference."
  - **Phase breakdown bars** per loaded domain: 100% stacked HTML/Tailwind bars for run A and run B (red throttling, amber limited, green/slate free).
  - **Metric delta table:** Metric, Run A, Run B, Δ, %, Verdict; `neutral` in grey, `not_comparable` shows its note; game panels show the FPS caveat.
  - **Lazy overlaid chart** (`_lazy_expansion`) with the phase strip. Game tests: aligned on benchmark start by default (`offset = bench_start_s` per run), with a toggle "align on test start".

- [ ] **Step 2: History page (`throttleid/ui/history.py`)**

- Add `self.compare_btn = ui.button("Compare (select 2)", icon="compare_arrows", on_click=self._compare_selected).props("outline dense")` next to `self.del_btn`, initially disabled.
- `_on_select`: enable when exactly 2 are selected; label `f"Compare #{a} vs #{b}"`.
- `_compare_selected`: `a, b = sorted(int(r["id"]) for r in self.table.selected)` (older = A) and `ui.navigate.to(f"/compare/{a}/{b}")`.
- Caption: "Click a session to open its report; tick two sessions to compare them, or any to delete them."
- Rename the existing "Compare across sessions" card to **"Metric trend"** (it plots one stored metric across all sessions) so it is not confused with the new feature; behaviour unchanged.

- [ ] **Step 3: Register the route in `live_app.py`**

```python
from throttleid.ui.compare import compare_page  # noqa: E402

@ui.page("/compare/{id_a}/{id_b}")
async def compare_runs(id_a: int, id_b: int) -> None:
    await compare_page(id_a, id_b)
```

- [ ] **Step 4: Checks**

- `./venv/Scripts/python.exe tests/check_compare.py; ./venv/Scripts/python.exe tests/check_report.py; ./venv/Scripts/python.exe tests/check_metrics.py; ./venv/Scripts/python.exe tests/check_game_ui.py; ./venv/Scripts/python.exe tests/check_livefeed.py`: all exit 0.
- Route smoke test in `check_compare.py`: start `live_app.py` on a free port with `THROTTLEID_DATA_DIR` set to a temp dir holding two synthetic sessions (as `check_livefeed.check_live_app` does), `GET /compare/1/2` returns 200 and the log has no `Traceback`. Never against the real `data/`.
- Browser check (only when no test session is running; never restart the dashboard during a session): open `/compare/1/2` on the real data and confirm Session 1 vs 2 reads **improved**, with Cinebench/Prime95 judged at the limit, and the RDR2 FPS row "not comparable (PresentMon frozen)".
- Update `CLAUDE.md` (compare page, `throttleid/compare.py`, `tests/check_compare.py`).
