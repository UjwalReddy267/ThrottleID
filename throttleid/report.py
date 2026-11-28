"""Run report logic: throttle timeline, per-test analysis, session verdicts (DESIGN section 3.11).

Pure functions over DataFrames loaded with ``csvlog.load_hwinfo_csv`` (+ rows from ``storage``).
Nothing here raises on odd data: problems become ``Finding`` objects with level "error"/"info".
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import gamedetect
from . import metrics as M
from . import storage
from .csvlog import load_hwinfo_csv
from .metrics import DEG, _arr, _cfg, _fmt_mmss, _nanmed

LOAD_KINDS = ("cinebench", "prime95", "furmark", "game")
KIND_LABEL = {"idle": "Idle", "cinebench": "Cinebench", "prime95": "Prime95",
              "furmark": "FurMark", "cooldown": "Cooldown", "game": "Game"}
GAME_FRAME_KEYS = ("fps_avg", "fps_1pct_low", "frametime_p99_ms", "gpu_bound_pct", "bench_duration_s",
                   "bench_segments", "fps_frozen_pct", "fps_rtss_pct")
_RANK = {"n/a": -1, "ok": 0, "limited": 1, "throttle": 2}
BOOST_FALLBACK_NOTE = "max boost estimated from the highest effective clock"


# ---- dataclasses --------------------------------------------------------------------------------
@dataclass
class Interval:
    domain: str       # "cpu" | "gpu"
    kind: str         # cpu_thermal | cpu_stapm | cpu_power | gpu_thermal | gpu_power
    level: str        # "throttle" | "limited"
    start_s: float
    end_s: float


@dataclass
class Finding:
    domain: str       # "cpu" | "gpu" | "system"
    level: str        # "throttle" | "limited" | "ok" | "info" | "error"
    title: str
    detail: str


@dataclass
class MetricRow:
    key: str
    label: str
    value: float | None
    unit: str
    meaning: str
    status: str       # "good" | "bad" | "neutral"


@dataclass
class TestReport:
    test: dict
    df: pd.DataFrame
    cpu_metrics: dict
    gpu_metrics: dict
    timeline: list[Interval]
    findings: list[Finding]
    verdict: dict[str, str]
    metric_rows: list[MetricRow]
    events: list[dict]
    # game tests: {"segments": [[start_s, end_s|None], ...], "detection": "auto"|"manual"|"none",
    #              "bench_detected": bool, "analysed_from_s": float, "analysed_to_s": float,
    #              "bench_text": "1:05–3:05 (auto)" | None}
    extra: dict = field(default_factory=dict)


@dataclass
class SessionReport:
    session: dict
    tests: list[TestReport]
    verdict: dict[str, str]
    findings: list[Finding]
    summary: dict = field(default_factory=dict)


# ---- timeline -----------------------------------------------------------------------------------
def _runs(cond: np.ndarray, t: np.ndarray, min_len_s: float) -> list[tuple[float, float]]:
    """(start_s, end_s) of runs of True; end is the next sample's time (or last + median dt)."""
    if cond.size == 0 or not cond.any():
        return []
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0
    edges = np.diff(np.concatenate(([0], cond.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)  # ends exclusive
    out = []
    for s, e in zip(starts, ends):
        t0 = float(t[s])
        t1 = float(t[e]) if e < t.size else float(t[-1]) + dt
        if t1 - t0 >= min_len_s - 1e-9:
            out.append((t0, t1))
    return out


def throttle_timeline(df: pd.DataFrame, cfg: dict | None = None, min_len_s: float = 3.0) -> list[Interval]:
    """Per-sample throttle/limit conditions (same rules as ``metrics.throttle_status``) as intervals."""
    try:
        return _throttle_timeline(df, cfg, min_len_s)
    except Exception:  # noqa: BLE001 - report must not die on odd data
        return []


def _throttle_timeline(df: pd.DataFrame, cfg: dict | None, min_len_s: float) -> list[Interval]:
    if df is None or len(df) == 0 or M.T_COL not in df.columns:
        return []
    c = _cfg(cfg)
    t = _arr(df, M.T_COL)
    cols = set(df.columns)

    def arr(name: str | tuple[str, ...] | None) -> np.ndarray | None:
        for n in ((name,) if isinstance(name, str) else (name or ())):
            if n in cols:
                return _arr(df, n)
        return None

    def ge(a: np.ndarray | None, thr: float) -> np.ndarray | None:
        return None if a is None else np.nan_to_num(a, nan=-np.inf) >= thr

    def flag(name: str) -> np.ndarray | None:
        a = arr(name)
        return None if a is None else M._flag(a)

    conds: list[tuple[str, str, str, np.ndarray]] = []   # domain, kind, level, mask

    th = ge(arr(M.LIMITERS["thermal"]), c["limit_pct"])
    if th is not None:
        conds.append(("cpu", "cpu_thermal", "throttle", th))
    st = ge(arr(M.LIMITERS["stapm"]), c["stapm_pct"])
    if st is not None:
        conds.append(("cpu", "cpu_stapm", "throttle", st))
    pw = ge(arr(M.CPU_POWER), 20.0)
    pm = [m for m in (ge(arr(M.LIMITERS[k]), c["limit_pct"]) for k in ("ppt_fast", "ppt_slow", "tdc", "edc"))
          if m is not None]
    if pm and pw is not None:
        conds.append(("cpu", "cpu_power", "limited", np.logical_or.reduce(pm) & pw))

    gp, gtemp, ghot = arr(M.GPU_POWER), arr(M.GPU_TEMP), arr(M.GPU_HOTSPOT)
    gl_name = next((n for n in df.columns if re.match(M.GPU_LOAD_RE, str(n))), None)
    loaded = None
    for m in (ge(gp, 20.0), ge(arr(gl_name) if gl_name else None, 30.0)):
        if m is not None:
            loaded = m if loaded is None else loaded | m

    def gate(m: np.ndarray) -> np.ndarray:
        return m if loaded is None else m & loaded
    cands = [m for m in (flag(M.GPU_PERF_THERMAL), ge(ghot, 100.0)) if m is not None]
    if cands:
        conds.append(("gpu", "gpu_thermal", "throttle", gate(np.logical_or.reduce(cands))))
    gpm = flag(M.GPU_PERF_POWER)
    if gpm is not None:
        conds.append(("gpu", "gpu_power", "limited", gate(gpm)))

    out = [Interval(d, k, lv, s, e) for d, k, lv, m in conds for s, e in _runs(m, t, min_len_s)]
    out.sort(key=lambda i: (i.start_s, i.kind))
    return out


# ---- helpers ------------------------------------------------------------------------------------
def _v(m: dict, key: str) -> float | None:
    x = m.get(key)
    return None if x is None else float(x[0])


def _worst(levels: list[str]) -> str:
    best = "ok"
    for lv in levels:
        if _RANK.get(lv, -1) > _RANK[best]:
            best = lv
    return best


def _max_boost(df: pd.DataFrame) -> tuple[float | None, bool]:
    """(max boost MHz, estimated?) for one test: max Frequency Limit - Global, else max effective clock."""
    if df is None or len(df) == 0:
        return None, False
    col = M.find_col(df, M.CPU_FREQ_LIMIT)
    if col:
        a = _arr(df, col)
        a = a[np.isfinite(a)]
        if a.size and a.max() > 0:
            return float(a.max()), False
    col = M.find_col(df, M.CPU_CLOCK)
    if col:
        a = _arr(df, col)
        a = a[np.isfinite(a)]
        if a.size:
            return float(a.max()), True
    return None, False


def _stapm_context(df: pd.DataFrame, power_sus: float | None) -> tuple[float | None, float | None, float | None]:
    """(package W before engagement, STAPM max % during load, engaged index time) for the STAPM finding."""
    ctx = M._load_ctx(df, M.CPU_POWER)
    col = M.find_col(df, M.LIMITERS["stapm"])
    if ctx is None or col is None:
        return None, None, None
    t, mask, lp, sus, start = ctx
    st, p = _arr(df, col), _arr(df, M.CPU_POWER)
    smax = float(np.nanmax(st[mask])) if np.isfinite(st[mask]).any() else None
    hit = np.flatnonzero(st[start:] >= M.STAPM_PCT)
    if not hit.size:
        return None, smax, None
    i = start + int(hit[0])
    sel = (t >= t[i] - 60.0) & (t < t[i]) & (np.arange(t.size) >= start)
    before = _nanmed(p[sel]) if sel.any() else _nanmed(p[max(start, i - 1):i + 1])
    return before, smax, float(t[i] - t[start])


def _fmt(x: float | None, nd: int = 0) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


# ---- findings -----------------------------------------------------------------------------------
def _cpu_findings(kind: str, test: dict, df: pd.DataFrame, m: dict, boost: float | None,
                  boost_est: bool, events: list[dict]) -> list[Finding]:
    F: list[Finding] = []
    sus_c, sus_p = _v(m, "sustained_clock_mhz"), _v(m, "sustained_power_w")
    tctl_max = _v(m, "tctl_max_c")
    boost = boost or None
    if boost is None and sus_c is not None:
        boost, boost_est = sus_c, True
    boost_txt = (f"{boost:.0f} MHz" + (" (highest clock seen)" if boost_est else "")) if boost else "n/a"

    # Thermal
    th = _v(m, "limiter_share_thermal_pct")
    if th is not None:
        if th >= 50:
            t_hit = _v(m, "time_to_thermal_limit_s")
            parts = [f"The CPU sat at its temperature limit (TjMax, Tctl up to {_fmt(tctl_max)} {DEG}C) "
                     f"for {th:.0f}% of the load"]
            if t_hit is not None:
                parts[0] += f", first reached {_fmt_mmss(t_hit)} into the run"
            if sus_c is not None and boost:
                pct = 100.0 * sus_c / boost
                parts.append(f"The firmware held clocks at {sus_c:.0f} MHz (sustained), {pct:.0f}% of the max boost "
                             f"{boost_txt}" + (", so the cost is small" if pct >= 95 else ""))
            if sus_p is not None:
                parts.append(f"Package power settled at {sus_p:.0f} W")
            F.append(Finding("cpu", "throttle", "CPU thermally throttling",
                             ". ".join(parts) + ". Heat, not the power budget, is what limits performance: the "
                             "cooler cannot remove more heat than this, so the CPU reduces speed to stay at TjMax."))
        elif th >= 10:
            F.append(Finding("cpu", "limited", "CPU reaches TjMax part of the time",
                             f"Thermal limit active for {th:.0f}% of the load (Tctl up to {_fmt(tctl_max)} {DEG}C). "
                             "Cooling is marginal at this load: short bursts hit the temperature ceiling and "
                             "clocks are trimmed while it does."))
        elif tctl_max is not None and tctl_max < 95:
            F.append(Finding("cpu", "ok", "Temperature headroom",
                             f"Max Tctl {tctl_max:.0f} {DEG}C, thermal limit active for only {th:.0f}% of the load. "
                             "The cooling keeps the CPU clear of TjMax at this load."))

    # STAPM
    t_st = _v(m, "time_to_stapm_s")
    st_share = _v(m, "limiter_share_stapm_pct")
    before, smax, _ = _stapm_context(df, sus_p)
    if t_st is not None and (st_share or 0) >= 10:
        pw = (f"; package power {before:.0f} W before vs {sus_p:.0f} W after" if before is not None and sus_p is not None
              else "")
        F.append(Finding("cpu", "throttle", f"Skin-temperature (STAPM) limit engaged after {_fmt_mmss(t_st)}",
                         f"STAPM was at its limit for {st_share:.0f}% of the load{pw}. STAPM is the sustained-power "
                         "budget that protects the chassis surface temperature; once it is used up the CPU is cut "
                         "back to a lower power regardless of how cool the die is."))
    elif t_st is not None:
        F.append(Finding("cpu", "info", "STAPM limit touched briefly",
                         f"STAPM reached its limit after {_fmt_mmss(t_st)} but only for {st_share or 0:.0f}% of the load."))
    elif smax is not None and smax >= 90:
        F.append(Finding("cpu", "info", "STAPM building up",
                         f"STAPM reached {smax:.0f}% without engaging. Longer loads will eventually be limited by the "
                         "skin-temperature budget."))

    # Power / current
    pl = {n: _v(m, f"limiter_share_{k}_pct") for k, n in
          (("ppt_fast", "PPT FAST"), ("ppt_slow", "PPT SLOW"), ("tdc", "TDC"), ("edc", "EDC"))}
    hot = {n: s for n, s in pl.items() if s is not None and s >= 20}
    if hot:
        txt = ", ".join(f"{n} {s:.0f}%" for n, s in hot.items())
        F.append(Finding("cpu", "limited", f"Power-limited by {' / '.join(hot)}",
                         f"Power/current limiter(s) at their cap for: {txt} of the load. This is a configured power "
                         "or current budget, not heat; a higher power limit (or a different power plan) would "
                         "raise performance if cooling allows."))

    # Burst vs sustained
    cr, pr = _v(m, "sustained_burst_clock_ratio"), _v(m, "sustained_burst_power_ratio")
    drops = [(name, 100 * (1 - r)) for name, r in (("clock", cr), ("power", pr)) if r is not None and r < 0.9]
    if drops:
        worst = max(d for _, d in drops)
        txt = " and ".join(f"{n} drops {d:.0f}%" for n, d in drops)
        F.append(Finding("cpu", "limited" if worst >= 15 else "info",
                         f"Clock drops {worst:.0f}% from burst to sustained" if cr is not None and cr < 0.9
                         else f"Power drops {worst:.0f}% from burst to sustained",
                         f"From the first 30 s of the load to the sustained second half, {txt} "
                         f"(burst {_fmt(_v(m, 'burst_clock_mhz'))} MHz / {_fmt(_v(m, 'burst_power_w'))} W, "
                         f"sustained {_fmt(sus_c)} MHz / {_fmt(sus_p)} W). Short benchmarks overstate what the "
                         "machine delivers in long runs."))

    # Cooling capacity
    wt = _v(m, "watts_at_tjmax_w")
    if wt is not None and th is not None and th >= 10:
        F.append(Finding("cpu", "info", f"Cooling capacity ≈ {wt:.0f} W at TjMax",
                         f"While held at TjMax the CPU sustained about {wt:.0f} W of package power. This is how much "
                         "heat the cooler removes at the temperature limit — higher is better cooling "
                         "(or fresher paste/thermal contact)."))

    # Prime95 errors
    if kind == "prime95":
        errs = [e for e in events if "prime95_error" in str(e.get("kind", ""))]
        if errs or test.get("status") == "failed":
            msg = "; ".join(str(e.get("message", "")) for e in errs[:3]) or str(test.get("stop_reason") or "")
            F.append(Finding("cpu", "error", "Prime95 reported calculation errors — unstable",
                             f"Prime95 flagged errors ({msg}). The CPU or memory produced wrong results under load, "
                             "which indicates instability (heat, voltage or an unstable overclock/undervolt)."))

    # VRM / spread
    vrm = _v(m, "vrm_max_c")
    if vrm is not None and vrm >= 100:
        F.append(Finding("cpu", "limited", "VRM running hot",
                         f"Voltage-regulator temperature reached {vrm:.0f} {DEG}C; VRMs can throttle the CPU's "
                         "current when they overheat."))
    sp = _v(m, "core_temp_spread_c")
    if sp is not None and sp > 15:
        F.append(Finding("cpu", "info", "Large core-to-core temperature spread",
                         f"Hottest and coolest core differ by {sp:.0f} {DEG}C during the sustained load, which can "
                         "point to uneven cooler contact."))
    return F


def _gpu_findings(test: dict, df: pd.DataFrame, m: dict) -> list[Finding]:
    F: list[Finding] = []
    sus_p, burst_p = _v(m, "gpu_sustained_power_w"), _v(m, "gpu_burst_power_w")
    sus_c, burst_c = _v(m, "gpu_sustained_clock_mhz"), _v(m, "gpu_burst_clock_mhz")
    tmax, hot, mj = _v(m, "gpu_temp_max_c"), _v(m, "gpu_hotspot_max_c"), _v(m, "gpu_mem_junction_max_c")
    th = _v(m, "gpu_limit_share_thermal_pct")
    pw = _v(m, "gpu_limit_share_power_pct")
    cr = _v(m, "gpu_sustained_burst_clock_ratio")

    if (th is not None and th >= 10) or (hot is not None and hot >= 100):
        ev = []
        if th is not None:
            ev.append(f"the GPU's thermal-limit flag was on for {th:.0f}% of the load")
        if tmax is not None:
            ev.append(f"GPU {tmax:.0f} {DEG}C" + (f" / hot spot {hot:.0f} {DEG}C" if hot is not None else ""))
        if burst_c and sus_c:
            ev.append(f"clock {burst_c:.0f} -> {sus_c:.0f} MHz")
        if burst_p and sus_p:
            ev.append(f"power {burst_p:.0f} -> {sus_p:.0f} W")
        F.append(Finding("gpu", "throttle", "GPU thermally throttling",
                         "Evidence: " + ", ".join(ev) + ". The GPU is lowering clocks/power to stay under its "
                         "temperature limit, so cooling (not the power budget) caps graphics performance."))
    if pw is not None and pw >= 50:
        low = sus_p is not None and sus_p <= 60
        txt = (f"GPU power-limit flag on for {pw:.0f}% of the load, sustained draw {_fmt(sus_p)} W. ")
        if low:
            F.append(Finding("gpu", "limited", f"GPU capped at ~{sus_p:.0f} W",
                             txt + "That is low for a discrete laptop GPU — the laptop may be in a low-power "
                             "mode (check the vendor control app / Windows power mode; many laptop GPUs can draw "
                             "100 W or more)."))
        else:
            F.append(Finding("gpu", "limited", f"GPU power-limited at {sus_p:.0f} W" if sus_p else "GPU power-limited",
                             txt + "The GPU is running into its configured power cap rather than heat."))
    if hot is not None and tmax is not None and hot_delta(df) is not None and hot_delta(df) > 20:
        d = hot_delta(df)
        F.append(Finding("gpu", "limited", "Large hot-spot delta — check paste/mount",
                         f"The hottest spot on the GPU die runs {d:.0f} {DEG}C above the reported GPU temperature "
                         "(median under load). A big gap suggests uneven contact between die and cooler."))
    if (tmax is not None and tmax >= 95) or (mj is not None and mj >= 95):
        F.append(Finding("gpu", "limited", "GPU or memory very hot",
                         f"GPU {_fmt(tmax)} {DEG}C, memory junction {_fmt(mj)} {DEG}C (>= 95 {DEG}C is close to "
                         "silicon limits)."))
    if cr is not None and cr < 0.9:
        d = 100 * (1 - cr)
        F.append(Finding("gpu", "limited" if d >= 15 else "info", f"GPU clock drops {d:.0f}% from burst to sustained",
                         f"Clock fell from {_fmt(burst_c)} MHz in the first 30 s to {_fmt(sus_c)} MHz sustained. "
                         "Short GPU benchmarks overstate what long gaming sessions deliver."))
    if not F and (tmax is not None or sus_p is not None):
        F.append(Finding("gpu", "ok", "GPU ran within limits",
                         f"No thermal flag, sustained {_fmt(sus_p)} W at max {_fmt(tmax)} {DEG}C."))
    return F


def hot_delta(df: pd.DataFrame) -> float | None:
    """Median (hot spot - GPU temperature) while the GPU is loaded."""
    return M.hot_delta(df)


def _idle_findings(m: dict, ambient: float | None) -> list[Finding]:
    F: list[Finding] = []
    tctl, pw = _v(m, "idle_tctl_c"), _v(m, "idle_package_power_w")
    if tctl is not None:
        if ambient is not None:
            d = tctl - ambient
            if d > 35:
                F.append(Finding("system", "info", "Hot idle",
                                 f"Idle Tctl {tctl:.0f} {DEG}C is {d:.0f} {DEG}C above the {ambient:.0f} {DEG}C room "
                                 "temperature (> 35 expected for a healthy idle). The machine starts every load "
                                 "already warm: check background activity, fan curve and cooler contact."))
            else:
                F.append(Finding("system", "info", "Idle temperature",
                                 f"Idle Tctl {tctl:.0f} {DEG}C, {d:.0f} {DEG}C above room temperature."))
        elif tctl > 60:
            F.append(Finding("system", "info", "Hot idle",
                             f"Idle Tctl {tctl:.0f} {DEG}C with no ambient temperature recorded."))
    if pw is not None and pw > 15:
        F.append(Finding("system", "info", "High idle power",
                         f"Idle package power {pw:.0f} W (healthy idle is typically below ~10 W): something is "
                         "using the CPU in the background or the power plan keeps clocks high."))
    elif pw is not None:
        F.append(Finding("system", "info", "Idle package power", f"{pw:.0f} W at idle."))
    return F


def _cooldown_findings(m: dict) -> list[Finding]:
    tau, fin, st = _v(m, "cooldown_tau_s"), _v(m, "cooldown_final_delta_c"), _v(m, "cooldown_start_tctl_c")
    if tau is None and fin is None:
        return []
    bits = []
    if st is not None:
        bits.append(f"started at {st:.0f} {DEG}C")
    if tau is not None:
        bits.append(f"fell 63% of the way to idle in {tau:.0f} s")
    if fin is not None:
        bits.append(f"ended {fin:+.1f} {DEG}C from the idle baseline")
    if fin is not None and fin > 3:
        title, lv = "Did not return to idle temperature", "info"
    elif tau is not None and tau <= 30:
        title, lv = "Cooled quickly", "info"
    elif tau is not None and tau > 120:
        title, lv = "Cooled slowly", "info"
    else:
        title, lv = "Cooldown", "info"
    return [Finding("system", lv, title, "Tctl " + ", ".join(bits) + ". Fast recovery means the cooler has "
                    "plenty of capacity once the load stops.")]


# ---- metric rows --------------------------------------------------------------------------------
def _st(good: bool | None, bad: bool | None) -> str:
    return "good" if good else "bad" if bad else "neutral"


def _row(m: dict, key: str, label: str, meaning: str, status_fn=None, value: float | None = None,
         unit: str | None = None) -> MetricRow | None:
    v = value if value is not None else _v(m, key)
    if v is None:
        return None
    u = unit if unit is not None else (m[key][1] if key in m else "")
    u = u.replace("�", DEG)
    return MetricRow(key, label, v, u, meaning, status_fn(v) if status_fn else "neutral")


def _metric_rows(kind: str, m: dict, boost: float | None, df: pd.DataFrame, ambient: float | None) -> list[MetricRow]:
    rows: list[MetricRow | None] = []
    if kind == "idle":
        tctl = _v(m, "idle_tctl_c")
        rows += [_row(m, "idle_tctl_c", "Idle CPU temperature", "Median Tctl at rest; lower means a cooler start.",
                      lambda v: _st(ambient is not None and v - ambient < 25, ambient is not None and v - ambient > 35))]
        if tctl is not None and ambient is not None:
            rows.append(_row(m, "idle_over_ambient_c", "Idle above room", "Idle Tctl minus the recorded room temperature.",
                             lambda v: _st(v < 25, v > 35), value=tctl - ambient, unit=f"{DEG}C"))
        rows += [_row(m, "idle_package_power_w", "Idle package power", "CPU power at rest; high values mean background load.",
                      lambda v: _st(v < 10, v > 15)),
                 _row(m, "idle_gpu_temp_c", "Idle GPU temperature", "GPU core temperature at rest.",
                      lambda v: _st(v < 45, v > 60))]
    elif kind == "cooldown":
        rows += [_row(m, "cooldown_start_tctl_c", "Temperature at start", "Tctl when the load ended."),
                 _row(m, "cooldown_tau_s", "Cooling time constant", "Seconds to fall 63% of the way to idle; shorter is better.",
                      lambda v: _st(v <= 30, v > 120)),
                 _row(m, "cooldown_final_delta_c", "Final offset from idle", "How far Tctl ended above the idle baseline.",
                      lambda v: _st(v <= 3, v > 3))]
    elif kind == "furmark":
        rows += [
            _row(m, "gpu_sustained_power_w", "Sustained GPU power", "Median board power in the second half of the load."),
            _row(m, "gpu_burst_power_w", "Burst GPU power", "Mean GPU power in the first 30 s."),
            _row(m, "gpu_sustained_clock_mhz", "Sustained GPU clock", "Median GPU clock in the second half of the load."),
            _row(m, "gpu_sustained_burst_clock_ratio", "Sustained / burst clock",
                 "1.00 means no clock loss over time; below 0.90 the GPU slows down as it heats up.",
                 lambda v: _st(v >= 0.97, v < 0.9)),
            _row(m, "gpu_temp_max_c", "GPU max temperature", "Peak core temperature under load.",
                 lambda v: _st(v < 80, v >= 95)),
            _row(m, "gpu_hotspot_max_c", "GPU hot spot max", "Hottest point on the die; thermal throttling starts near 100.",
                 lambda v: _st(v < 90, v >= 100)),
            _row(m, "gpu_hotspot_delta_c", "Hot spot above GPU temp", "Gap between hot spot and core temperature; > 20 suggests poor contact.",
                 lambda v: _st(v < 15, v > 20), value=hot_delta(df), unit=f"{DEG}C"),
            _row(m, "gpu_mem_junction_max_c", "Memory junction max", "Video memory peak temperature.",
                 lambda v: _st(v < 90, v >= 95)),
            _row(m, "gpu_limit_share_thermal_pct", "Thermal limit share", "Share of the load the GPU reported a thermal slowdown.",
                 lambda v: _st(v < 10, v >= 10)),
            _row(m, "gpu_limit_share_power_pct", "Power limit share", "Share of the load the GPU was held by its power cap.",
                 lambda v: _st(v < 20, v >= 50)),
            _row(m, "gpu_fan_max_rpm", "GPU fan max", "Peak fan speed; maxed fans with high temps mean cooling is saturated."),
        ]
    elif kind == "game":
        sus_c = _v(m, "sustained_clock_mhz")
        rows += [
            _row(m, "fps_avg", "Average FPS", "Mean frame rate over the benchmark."),
            _row(m, "fps_1pct_low", "1% low FPS", "1st-percentile frame rate: the stutter floor. Far below the average means uneven frame pacing.",
                 lambda v: _st(v >= 0.7 * (_v(m, "fps_avg") or 0), v < 0.5 * (_v(m, "fps_avg") or 0))),
            _row(m, "frametime_p99_ms", "Frame time p99", "99% of frames were rendered at least this fast (ms)."),
            _row(m, "gpu_bound_pct", "GPU-bound frames", "Share of frames where the GPU was busy for >= 90% of the frame time; low means the CPU (or a frame cap) limits FPS."),
            _row(m, "bench_duration_s", "Benchmark length", "Seconds of data analysed."),
            _row(m, "limiter_share_thermal_pct", "CPU time at thermal limit", "Share of the benchmark the CPU sat at TjMax.",
                 lambda v: _st(v < 10, v >= 50)),
            _row(m, "sustained_clock_mhz", "Sustained CPU clock", "Median effective CPU clock in the second half of the benchmark."),
            _row(m, "boost_pct", "CPU clock vs max boost", "Sustained CPU clock as a share of the maximum boost clock.",
                 lambda v: _st(v >= 80, v < 60),
                 value=(100.0 * sus_c / boost if sus_c and boost else None), unit="%"),
            _row(m, "sustained_power_w", "CPU package power", "Median CPU package power in the second half of the benchmark."),
            _row(m, "gpu_sustained_power_w", "GPU power", "Median GPU board power in the second half of the benchmark."),
            _row(m, "gpu_temp_max_c", "GPU max temperature", "Peak GPU core temperature.", lambda v: _st(v < 80, v >= 95)),
            _row(m, "gpu_hotspot_max_c", "GPU hot spot max", "Hottest point on the GPU die; thermal throttling starts near 100.",
                 lambda v: _st(v < 90, v >= 100)),
            _row(m, "gpu_limit_share_thermal_pct", "GPU thermal limit share", "Share of the benchmark the GPU reported a thermal slowdown.",
                 lambda v: _st(v < 10, v >= 10)),
        ]
    else:  # cinebench / prime95
        sus_c = _v(m, "sustained_clock_mhz")
        rows += [
            _row(m, "limiter_share_thermal_pct", "Time at thermal limit", "Share of the load the CPU sat at TjMax; high means heat limits performance.",
                 lambda v: _st(v < 10, v >= 50)),
            _row(m, "limiter_share_stapm_pct", "Time at STAPM limit", "Share of the load the skin-temperature power budget was used up.",
                 lambda v: _st(v < 1, v >= 10)),
            _row(m, "power_limiter_share_pct", "Time at power/current limit", "Share of the load any of PPT/TDC/EDC was at its cap (not heat).",
                 lambda v: _st(v < 20, v >= 20),
                 value=max([x for x in (_v(m, f"limiter_share_{k}_pct") for k in ("ppt_fast", "ppt_slow", "tdc", "edc"))
                            if x is not None], default=None), unit="%"),
            _row(m, "tctl_max_c", "Peak CPU temperature", "Highest Tctl during the load.", lambda v: _st(v < 90, v >= 99)),
            _row(m, "tjmax_headroom_c", "Headroom to TjMax", "100 minus the 95th-percentile Tctl; more headroom = more cooling margin.",
                 lambda v: _st(v >= 5, v < 1)),
            _row(m, "sustained_clock_mhz", "Sustained clock", "Median effective clock in the second half of the load."),
            _row(m, "boost_pct", "Clock vs max boost", "Sustained clock as a share of the CPU's maximum boost clock.",
                 lambda v: _st(v >= 95, v < 80),
                 value=(100.0 * sus_c / boost if sus_c and boost else None), unit="%"),
            _row(m, "sustained_power_w", "Sustained package power", "Median CPU package power in the second half of the load."),
            _row(m, "watts_at_tjmax_w", "Cooling capacity at TjMax", "Package power the cooler sustains at the temperature limit; higher is better cooling."),
            _row(m, "sustained_burst_clock_ratio", "Sustained / burst clock", "1.00 means no clock loss over time; below 0.90 the CPU slows down as it heats up.",
                 lambda v: _st(v >= 0.97, v < 0.9)),
            _row(m, "time_to_thermal_limit_s", "Time to thermal limit", "Seconds from load start until TjMax; shorter means less thermal headroom.",
                 lambda v: _st(v > 300, v < 30)),
            _row(m, "time_to_stapm_s", "Time to STAPM limit", "Seconds from load start until the STAPM budget ran out."),
            _row(m, "vrm_max_c", "VRM max temperature", "Voltage-regulator peak temperature.", lambda v: _st(v < 85, v >= 100)),
        ]
    return [r for r in rows if r is not None]


# ---- analyse_test -------------------------------------------------------------------------------
def analyse_test(test: dict, df: pd.DataFrame, ambient_c: float | None = None,
                 idle: "TestReport | None" = None, events: list[dict] | None = None,
                 max_boost_mhz: float | None = None) -> TestReport:
    """Analyse one test. ``max_boost_mhz`` (session-wide max of Frequency Limit - Global) is optional."""
    events = list(events or [])
    kind = str(test.get("kind") or "")
    rep = TestReport(test=test, df=df if df is not None else pd.DataFrame(), cpu_metrics={}, gpu_metrics={},
                     timeline=[], findings=[], verdict={"cpu": "n/a", "gpu": "n/a"}, metric_rows=[], events=events)
    try:
        _analyse_into(rep, kind, ambient_c, idle, max_boost_mhz)
    except Exception as exc:  # noqa: BLE001
        rep.findings.append(Finding("system", "error", "Analysis failed", f"{type(exc).__name__}: {exc}"))
    return rep


def _analyse_into(rep: TestReport, kind: str, ambient: float | None, idle: "TestReport | None",
                  max_boost: float | None) -> None:
    df, test, F = rep.df, rep.test, rep.findings
    if df is None or len(df) < 3:
        F.append(Finding("system", "error", "No data", "The test's log has too few samples to analyse."))
        return
    st = test.get("status")
    if st in ("aborted", "failed"):
        why = test.get("stop_reason") or ""
        F.append(Finding("system", "error" if st == "failed" else "info", f"Test {st}",
                         f"{KIND_LABEL.get(kind, kind)} was {st}" + (f": {why}" if why else "")
                         + ". Results cover only the part that ran."))

    if kind == "idle":
        m = M.compute_idle_metrics(df)
        rep.cpu_metrics = m
        F += _idle_findings(m, ambient)
        rep.metric_rows = _metric_rows(kind, m, None, df, ambient)
        return
    if kind == "cooldown":
        idle_tctl = _v(idle.cpu_metrics, "idle_tctl_c") if idle is not None else None
        m = M.compute_cooldown_metrics(df, idle_tctl)
        rep.cpu_metrics = m
        if idle_tctl is None:
            F.append(Finding("system", "info", "No idle baseline",
                             "Cooldown speed can't be judged without an idle baseline from the same session."))
        F += _cooldown_findings(m)
        rep.metric_rows = _metric_rows(kind, m, None, df, ambient)
        return

    rep.timeline = throttle_timeline(df)
    if kind == "game":
        _analyse_game(rep, ambient, max_boost)
        return
    if kind == "furmark":
        m = M.compute_gpu_metrics(df, ambient)
        rep.gpu_metrics = m
        if not m:
            F.append(Finding("gpu", "info", "No GPU load detected", "GPU power never rose, so nothing could be judged."))
            return
        F += _gpu_findings(test, df, m)
        rep.metric_rows = _metric_rows(kind, m, None, df, ambient)
        rep.verdict["gpu"] = _worst([f.level for f in F if f.domain == "gpu" and f.level in _RANK])
        return
    # cinebench / prime95 (and unknown kinds: treat as CPU load)
    m = M.compute_cpu_metrics(df, ambient)
    rep.cpu_metrics = m
    boost, est = (max_boost, False) if max_boost else _max_boost(df)
    if not m:
        F.append(Finding("cpu", "info", "No CPU load detected", "Package power never rose, so nothing could be judged."))
        return
    F += _cpu_findings(kind, test, df, m, boost, est, rep.events)
    rep.metric_rows = _metric_rows(kind, m, boost, df, ambient)
    rep.verdict["cpu"] = _worst([f.level for f in F if f.domain == "cpu" and f.level in _RANK])


# ---- game tests ---------------------------------------------------------------------------------
def segments_from_events(events: list[dict]) -> tuple[list[list], bool]:
    """Benchmark segments [[start_s, end_s|None], ...] from stored benchmark_start/_end events, plus
    whether any mark was manual. Events are in storage order."""
    segs: list[list] = []
    manual = False
    for e in events:
        kind, msg, t = e.get("kind"), str(e.get("message") or ""), e.get("t_s")
        if t is None:
            continue
        if kind == "benchmark_start":
            segs.append([float(t), None])
            manual = manual or "(manual)" in msg
        elif kind == "benchmark_end" and segs and segs[-1][1] is None:
            segs[-1][1] = float(t)
            manual = manual or "(manual)" in msg
    return segs, manual


def _span(segs: list[list], t_last: float) -> str:
    return ", ".join(f"{_fmt_mmss(s)}–{_fmt_mmss(t_last if e is None else e)}" for s, e in segs)


def _game_findings(m: dict, segs: list[list], how: str, t_last: float) -> list[Finding]:
    F: list[Finding] = []
    if segs:
        n = len(segs)
        title = (f"Benchmark detected {_span(segs, t_last)} ({how})" if n == 1
                 else f"{n} benchmark runs detected: {_span(segs, t_last)} ({how})")
        F.append(Finding("system", "info", title,
                         "CPU and GPU results below cover only the benchmark part of the recording; menus, "
                         "loading and the idle tail are excluded."))
    else:
        F.append(Finding("system", "info",
                         "Benchmark not detected — whole in-game period analysed; use the manual marks next time",
                         "No sustained step in load or frame rate was found, so every sample after the game "
                         "started is analysed, including menus and loading screens. Use 'Benchmark started now' "
                         "and 'Benchmark ended now' during the run to mark it precisely."))
    frozen = _v(m, "fps_frozen_pct")
    if frozen is not None and frozen >= 20:
        F.append(Finding("gpu", "info",
                         f"FPS not recorded for {frozen:.0f}% of the benchmark (PresentMon readings frozen)",
                         "HWiNFO's PresentMon kept repeating one frame-rate value instead of measuring the game, "
                         "and RTSS was not reporting it either, so those samples are left out of the FPS results. "
                         "Keep RivaTuner Statistics Server (RTSS) running during game benchmarks - ThrottleID reads "
                         "its frame rate directly; temperatures, clocks and power are unaffected."))
    avg, low, p99 = _v(m, "fps_avg"), _v(m, "fps_1pct_low"), _v(m, "frametime_p99_ms")
    if avg is not None:
        bits = [f"1% low {low:.0f} FPS" if low is not None else None,
                f"frame time p99 {p99:.1f} ms" if p99 is not None else None]
        stutter = low is not None and avg > 0 and low < 0.5 * avg
        rt = _v(m, "fps_rtss_pct") or 0.0
        src = "RTSS" if rt >= 99 else "PresentMon" if rt <= 1 else f"RTSS {rt:.0f}%, PresentMon for the rest"
        bits.append(f"source: {src}")
        F.append(Finding("gpu", "limited" if stutter else "info",
                         f"{avg:.0f} FPS average" + (f", {low:.0f} FPS 1% low" if low is not None else ""),
                         ", ".join(b for b in bits if b) + ("." if any(bits) else "")
                         + (" The 1% low is under half the average: noticeable stutter." if stutter else "")))
    gb = _v(m, "gpu_bound_pct")
    if gb is not None:
        if gb >= 60:
            F.append(Finding("gpu", "info", f"GPU-bound {gb:.0f}% of frames",
                             "The GPU was the limiting part for most frames, so graphics settings and GPU "
                             "cooling/power decide the frame rate; the CPU had spare time."))
        elif gb <= 40:
            F.append(Finding("gpu", "info", f"CPU-bound ({100 - gb:.0f}% of frames not GPU-limited)",
                             "The GPU often waited for the CPU (or a frame cap) — CPU clocks and throttling matter "
                             "more here than GPU power."))
        else:
            F.append(Finding("gpu", "info", f"Mixed load: GPU-bound {gb:.0f}% of frames",
                             "Both CPU and GPU limited the frame rate at different times."))
    return F


def _analyse_game(rep: TestReport, ambient: float | None, max_boost: float | None) -> None:
    df, test, F = rep.df, rep.test, rep.findings
    t = _arr(df, M.T_COL)
    t_last = float(t[-1]) if t is not None and len(t) else 0.0
    segs, manual = segments_from_events(rep.events)
    how = "manual" if manual else "auto"
    if not segs:
        segs = gamedetect.detect_segments(df)
        how = "auto"
    if not segs:  # state machine found nothing: whole-recording fallback
        segs = gamedetect.detect_offline(df)
        how = "auto, found after the run"
    mask = gamedetect.benchmark_mask(df, segs) if segs else np.zeros(len(df), dtype=bool)
    if mask.sum() < 3:
        segs, how, mask = [], "none", np.zeros(len(df), dtype=bool)
    from_s = segs[0][0] if segs else None
    if not segs:  # whole in-game period
        start = next((float(e["t_s"]) for e in rep.events if e.get("kind") == "game_detected"), None)
        if start is None:
            det = gamedetect.GameDetector()
            det.update(df)
            start = det.game_start_s
        from_s = 0.0 if start is None else float(start)
        mask = (t >= from_s) if t is not None else np.ones(len(df), dtype=bool)
    sub = df[mask].reset_index(drop=True)
    allm = M.compute_game_metrics(df, mask, ambient)
    cpu_m = {k: v for k, v in allm.items() if k not in GAME_FRAME_KEYS and not k.startswith("gpu_")}
    gpu_m = {k: v for k, v in allm.items() if k in GAME_FRAME_KEYS or k.startswith("gpu_")}
    rep.cpu_metrics, rep.gpu_metrics = cpu_m, gpu_m
    rep.extra = {"segments": [list(sg) for sg in segs], "detection": how, "bench_detected": bool(segs),
                 "analysed_from_s": from_s, "analysed_to_s": t_last,
                 "bench_text": f"{_span(segs, t_last)} ({how})" if segs else None}
    if not allm:
        F.append(Finding("system", "info", "No game data", "The recording has too few samples to analyse."))
        return
    F += _game_findings(allm, segs, how, t_last)
    boost, est = (max_boost, False) if max_boost else _max_boost(sub)
    if cpu_m:
        F += _cpu_findings("game", test, sub, cpu_m, boost, est, rep.events)
    else:
        F.append(Finding("cpu", "info", "No CPU load detected", "Package power never rose, so nothing could be judged."))
    if _v(allm, "gpu_sustained_power_w") is not None:
        F += _gpu_findings(test, sub, gpu_m)
    else:
        F.append(Finding("gpu", "info", "No GPU load detected", "GPU power never rose, so nothing could be judged."))
    rep.metric_rows = _metric_rows("game", allm, boost, sub, ambient)
    for dom, has in (("cpu", bool(cpu_m)), ("gpu", _v(allm, "gpu_sustained_power_w") is not None)):
        if has:
            rep.verdict[dom] = _worst([f.level for f in F if f.domain == dom and f.level in _RANK])


# ---- analyse_session ----------------------------------------------------------------------------
def _info_rank(f: Finding) -> int:
    if f.level == "throttle":
        return 0
    if f.level == "limited":
        return 1
    if f.level == "error":
        return 2
    if f.level == "info" and re.search(r"Cooling capacity|score", f.title):
        return 3
    return {"info": 4, "ok": 5}.get(f.level, 6)


def analyse_session(conn: sqlite3.Connection, session_id: int, data_dir: Path) -> SessionReport:
    data_dir = Path(data_dir)
    session = storage.get_session(conn, session_id) or {"id": session_id, "status": "missing"}
    tests = storage.get_tests(conn, session_id) if session.get("status") != "missing" else []
    ambient = session.get("ambient_c")

    loaded: list[tuple[dict, pd.DataFrame | None, str | None]] = []
    for t in tests:
        df, err = None, None
        p = storage.abs_path(t["csv_path"], data_dir) if t.get("csv_path") else None
        if p is None or not p.exists():
            err = "CSV file is missing"
        else:
            try:
                df = load_hwinfo_csv(p)
            except Exception as exc:  # noqa: BLE001
                err = f"CSV could not be read ({type(exc).__name__}: {exc})"
        loaded.append((t, df, err))

    boosts = [b for _, d, _ in loaded if d is not None for b, e in [_max_boost(d)] if b and not e]
    boost = max(boosts) if boosts else None
    if boost is None:
        est = [b for _, d, _ in loaded if d is not None for b, _e in [_max_boost(d)] if b]
        boost = max(est) if est else None

    reports: list[TestReport] = []
    idle_rep: TestReport | None = None
    for t, df, err in loaded:
        try:
            events = storage.get_events(conn, t["id"])
        except Exception:  # noqa: BLE001
            events = []
        if df is None:
            rep = TestReport(test=t, df=pd.DataFrame(), cpu_metrics={}, gpu_metrics={}, timeline=[], findings=[
                Finding("system", "error", "Test data unavailable", err or "No data"), ],
                verdict={"cpu": "n/a", "gpu": "n/a"}, metric_rows=[], events=events)
        else:
            rep = analyse_test(t, df, ambient, idle_rep, events, boost)
        if t.get("kind") == "idle" and idle_rep is None and rep.cpu_metrics:
            idle_rep = rep
        reports.append(rep)

    verdict = {}
    for dom in ("cpu", "gpu"):
        vs = [r.verdict[dom] for r in reports if r.test.get("kind") in LOAD_KINDS and r.verdict[dom] != "n/a"]
        verdict[dom] = _worst(vs) if vs else "n/a"

    pool: list[Finding] = []
    for r in reports:
        label = KIND_LABEL.get(r.test.get("kind"), str(r.test.get("kind")))
        if r.test.get("kind") == "game" and r.test.get("label"):
            label = f"Game: {r.test['label']}"
        loadk = r.test.get("kind") in LOAD_KINDS
        for f in r.findings:
            if loadk or f.level == "error":
                pool.append(Finding(f.domain, f.level, f"{f.title} ({label})", f.detail))
            elif r.test.get("kind") == "idle" and f.title == "Hot idle":
                pool.append(Finding(f.domain, f.level, f.title, f.detail))
        if r.test.get("kind") == "cinebench" and r.test.get("score"):
            pool.append(Finding("cpu", "info", f"Cinebench score {r.test['score']:.0f}",
                                f"Multi-core Cinebench result for this run. Compare it against the same machine "
                                "under another power plan or after repasting to quantify the throttling cost."))
    seen, top = set(), []
    for f in sorted(pool, key=_info_rank):  # stable: keeps test order within a rank
        if f.title in seen:
            continue
        seen.add(f.title)
        top.append(f)
    findings = top[:8]
    if not findings:
        findings = [Finding("system", "info", "Nothing to report", "No load test produced usable data.")]

    dur = None
    try:
        from datetime import datetime
        if session.get("started_at") and session.get("ended_at"):
            dur = (datetime.fromisoformat(session["ended_at"]) - datetime.fromisoformat(session["started_at"])).total_seconds()
    except Exception:  # noqa: BLE001
        dur = None
    score = next((r.test.get("score") for r in reports if r.test.get("kind") == "cinebench" and r.test.get("score")), None)
    summary = {"cinebench_score": score, "duration_s": dur, "max_boost_mhz": boost,
               "ambient_c": ambient, "power_plan": session.get("power_plan"), "status": session.get("status")}
    return SessionReport(session=session, tests=reports, verdict=verdict, findings=findings, summary=summary)
