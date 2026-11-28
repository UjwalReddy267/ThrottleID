"""Metric, phase and stop-rule functions over HWiNFO-style DataFrames.

Input contract: numeric columns named exactly like HWiNFO CSV headers, Yes/No columns as bool/0/1,
plus ``t_s`` (elapsed seconds, float). Nothing here raises on missing data: functions return None
(or empty dict / (False, "")) instead.

Config (``cfg`` dict, any subset; missing keys fall back to ``DEFAULT_CFG``):
    prime95_min_s / prime95_max_s      CPU stress duration bounds (720 / 1500)
    furmark_min_s / furmark_max_s      GPU stress duration bounds (480 / 900)
    window_s                           stability window for stop rules (180)
    power_tol                          allowed |rolling-median power - mean| / mean (0.02)
    slope_max_c_per_min                max |temperature slope| for "steady" (0.1)
    limit_pct                          a limiter counts as active at >= this % (98)
    stapm_pct                          STAPM counts as engaged at >= this % (99, see STAPM_PCT)
    stapm_hold_s                       STAPM must stay engaged this long (180)
    stapm_hold_frac                    fraction of window samples that must be engaged (0.9)
    no_stapm_after_s                   stop without STAPM after this much load time (1200)
    idle_min_s / idle_slope_window_s / idle_slope_max_c_per_min / idle_power_cv_max   idle baseline
    cooldown_margin_c                  "cooled down" when Tctl <= idle Tctl + this (3)
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

DEG = "°"

DEFAULT_CFG: dict[str, float] = {
    "prime95_min_s": 720.0, "prime95_max_s": 1500.0,
    "furmark_min_s": 480.0, "furmark_max_s": 900.0,
    "window_s": 180.0, "power_tol": 0.02, "slope_max_c_per_min": 0.1,
    "limit_pct": 98.0, "stapm_pct": 99.0, "stapm_hold_s": 180.0, "stapm_hold_frac": 0.9,
    "no_stapm_after_s": 1200.0,
    "idle_min_s": 120.0, "idle_slope_window_s": 60.0,
    "idle_slope_max_c_per_min": 0.2, "idle_power_cv_max": 0.10,
    "cooldown_margin_c": 3.0,
}

# ---- column names -------------------------------------------------------------------------------
T_COL = "t_s"
CPU_POWER = "CPU Package Power [W]"
CPU_CLOCK = "Core Effective Clocks (avg) [MHz]"
CPU_TCTL = (f"CPU (Tctl/Tdie) [{DEG}C]", f"CPU Tctl/Tdie [{DEG}C]", f"CPU (Tdie) [{DEG}C]")
CPU_VRM = (f"CPU VDDCR_VDD VRM (SVI3 TFN) [{DEG}C]",)
CPU_VRM_RE = rf"^CPU VDDCR_VDD VRM.*\[{DEG}C\]$"
CPU_FREQ_LIMIT = "Frequency Limit - Global [MHz]"
CPU_FAN = "CPU Fan [RPM]"
CPU_USAGE = "Total CPU Usage [%]"
CORE_TEMP_RE = rf"^Core\d+ \(CCD\d+\) \[{DEG}C\]$"
CORE_CLOCK_RE = r"^Core \d+ T\d+ Effective Clock \[MHz\]$"
LIMITERS: dict[str, str] = {
    "thermal": "Thermal Limit [%]",
    "stapm": "APU STAPM Limit [%]",
    "ppt_fast": "CPU PPT FAST Limit [%]",
    "ppt_slow": "CPU PPT SLOW Limit [%]",
    "tdc": "CPU TDC Limit [%]",
    "edc": "CPU EDC Limit [%]",
}
# STAPM is a slowly integrating budget (97.8 -> 100 over minutes); the power drop happens at ~99%.
STAPM_PCT = 99.0
GPU_POWER = "GPU Power [W]"
GPU_TEMP = f"GPU Temperature [{DEG}C]"
GPU_CLOCK = "GPU Clock [MHz]"
GPU_HOTSPOT = f"GPU Hot Spot Temperature [{DEG}C]"
GPU_MEMJ = f"GPU Memory Junction Temperature [{DEG}C]"
GPU_FAN = "GPU Fan [RPM]"
GPU_LOAD = "GPU Core Load [%]"
# Frame-rate sources. RTSS (read directly from RivaTuner, see rtss.py) is preferred; HWiNFO's PresentMon
# sensor is the fallback - it can freeze on a stale value (windowed games, some titles like Cyberpunk).
RTSS_FPS = "RTSS Framerate [FPS]"
RTSS_FRAME_TIME = "RTSS Frame Time [ms]"
PM_FPS_COLS = ("Framerate (Presented) [FPS]", "Framerate (Displayed) [FPS]", "Framerate [FPS]")
PM_FRAME_TIME_COLS = ("Frame Time [ms]", "Frame Time (Presented) [ms]")
FPS_COLS = (RTSS_FPS,) + PM_FPS_COLS
FRAME_TIME_COLS = (RTSS_FRAME_TIME,) + PM_FRAME_TIME_COLS
GPU_BUSY_COLS = ("GPU Busy [ms]",)
GPU_LOAD_RE = r"^GPU (Core )?(Load|Utilization) \[%\]$"
GPU_PERF_THERMAL = "Performance Limit - Thermal [Yes/No]"
GPU_PERF_POWER = "Performance Limit - Power [Yes/No]"
GPU_PERF_VOLTAGE = ("Performance Limit - Reliability Voltage [Yes/No]", "Performance Limit - Max Operating Voltage [Yes/No]")
GPU_LIMIT_RE = re.compile(r"^Performance Limit - (.+) \[Yes/No\]$")


# ---- resolvers / small helpers ------------------------------------------------------------------
def find_col(df: pd.DataFrame, names: str | tuple[str, ...] | list[str], regex: str | None = None) -> str | None:
    """First exact-name match that has any data, else first regex match, else None."""
    if isinstance(names, str):
        names = (names,)
    for n in names:
        if n in df.columns and df[n].notna().any():
            return n
    if regex:
        rx = re.compile(regex)
        for c in df.columns:
            if rx.match(str(c)) and df[c].notna().any():
                return c
    return None


def find_cols(df: pd.DataFrame, regex: str) -> list[str]:
    rx = re.compile(regex)
    return [c for c in df.columns if rx.match(str(c)) and df[c].notna().any()]


def _arr(df: pd.DataFrame, col: str | None) -> np.ndarray | None:
    if col is None or col not in df.columns:
        return None
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _t(df: pd.DataFrame) -> np.ndarray | None:
    if T_COL not in df.columns or len(df) < 2:
        return None
    return _arr(df, T_COL)


def _cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULT_CFG, **(cfg or {})}


def _nanmed(a: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def _nanmean(a: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else None


def _nanmax(a: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else None


def _ratio(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None or b == 0 else a / b


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _fmt_mmss(s: float) -> str:
    s = int(round(max(s, 0)))
    return f"{s // 60}:{s % 60:02d}"


def _flag(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=0.0) > 0.5


def loaded_mask(df: pd.DataFrame, power_col: str) -> np.ndarray | None:
    """Boolean array: power > 50% of the max power in df."""
    p = _arr(df, power_col)
    if p is None or not np.isfinite(p).any():
        return None
    return np.nan_to_num(p, nan=-np.inf) > 0.5 * np.nanmax(p)


def slope_per_min(t: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(t[ok]) <= 0:
        return None
    return float(np.polyfit(t[ok], y[ok], 1)[0] * 60.0)


def _window(t: np.ndarray, window_s: float) -> tuple[int, bool]:
    """Start index of the trailing window and whether the data actually covers it."""
    i0 = int(np.searchsorted(t, t[-1] - window_s))
    return i0, (t[-1] - t[i0]) >= 0.93 * window_s


def _power_stable(t: np.ndarray, p: np.ndarray, tol: float) -> bool:
    """Rolling median (~10 s) of p stays within +-tol of the window mean."""
    ok = np.isfinite(p)
    if ok.sum() < 5:
        return False
    dt = float(np.median(np.diff(t))) or 1.0
    k = max(1, int(round(10.0 / dt)))
    med = pd.Series(p).rolling(k, center=True, min_periods=1).median().to_numpy()
    mean = float(np.nanmean(p))
    return mean > 0 and bool(np.nanmax(np.abs(med - mean)) <= tol * mean)


def _slope_ok(t: np.ndarray, y: np.ndarray, limit: float) -> bool:
    s = slope_per_min(t, y)
    return s is not None and abs(s) < limit


def _sustained_idx(mask: np.ndarray) -> np.ndarray:
    """Positions of the last 50% of loaded samples."""
    lp = np.flatnonzero(mask)
    return lp[len(lp) // 2:]


def _load_ctx(df: pd.DataFrame, power_col: str):
    """(t, loaded mask, loaded positions, sustained positions, load start index) or None."""
    t = _t(df)
    mask = loaded_mask(df, power_col)
    if t is None or mask is None or not mask.any():
        return None
    return t, mask, np.flatnonzero(mask), _sustained_idx(mask), int(np.argmax(mask))


def _put(out: dict, name: str, value: float | None, unit: str) -> None:
    if value is not None and np.isfinite(value):
        out[name] = (float(value), unit)


# ---- CPU metrics --------------------------------------------------------------------------------
def limiter_share(df: pd.DataFrame, mask: np.ndarray, limit_pct: float = 98.0) -> dict[str, float]:
    out: dict[str, float] = {}
    n = int(mask.sum())
    for key, col in LIMITERS.items():
        a = _arr(df, col) if find_col(df, col) else None
        if a is not None and n:
            thr = STAPM_PCT if key == "stapm" else limit_pct
            out[key] = float(100.0 * np.count_nonzero(a[mask] >= thr) / n)
    return out


def time_to_limit(t: np.ndarray, a: np.ndarray, start: int, limit_pct: float = 98.0) -> float | None:
    hit = np.flatnonzero(a[start:] >= limit_pct)
    return float(t[start + hit[0]] - t[start]) if hit.size else None


def compute_cpu_metrics(df: pd.DataFrame, ambient_c: float | None = None) -> dict[str, tuple[float, str]]:
    ctx = _load_ctx(df, CPU_POWER)
    if ctx is None:
        return {}
    t, mask, lp, sus, start = ctx
    p = _arr(df, CPU_POWER)
    out: dict[str, tuple[float, str]] = {}

    for key, share in limiter_share(df, mask).items():
        _put(out, f"limiter_share_{key}_pct", share, "%")

    thermal = _arr(df, LIMITERS["thermal"]) if find_col(df, LIMITERS["thermal"]) else None
    stapm = _arr(df, LIMITERS["stapm"]) if find_col(df, LIMITERS["stapm"]) else None
    tctl_col = find_col(df, CPU_TCTL)
    tctl = _arr(df, tctl_col)
    clk_col = find_col(df, CPU_CLOCK)
    clk = _arr(df, clk_col)

    sus_p = _nanmed(p[sus])
    _put(out, "sustained_power_w", sus_p, "W")
    if thermal is not None:
        at_tj = mask & (thermal >= 98.0)
        _put(out, "watts_at_tjmax_w", _nanmed(p[at_tj]), "W")
        _put(out, "time_to_thermal_limit_s", time_to_limit(t, thermal, start), "s")
    if stapm is not None:
        _put(out, "time_to_stapm_s", time_to_limit(t, stapm, start, STAPM_PCT), "s")

    burst = lp[t[lp] - t[start] < 30.0]
    burst_p = _nanmean(p[burst])
    _put(out, "burst_power_w", burst_p, "W")
    _put(out, "sustained_burst_power_ratio", _ratio(sus_p, burst_p), "ratio")

    if clk is not None:
        sus_c, burst_c = _nanmed(clk[sus]), _nanmean(clk[burst])
        _put(out, "burst_clock_mhz", burst_c, "MHz")
        _put(out, "sustained_clock_mhz", sus_c, "MHz")
        _put(out, "sustained_burst_clock_ratio", _ratio(sus_c, burst_c), "ratio")
        _put(out, "clock_per_watt_mhz_per_w", _ratio(sus_c, sus_p), "MHz/W")
        c = clk[sus][np.isfinite(clk[sus])]
        _put(out, "clock_p1_mhz", float(np.percentile(c, 1)) if c.size else None, "MHz")
        fl_col = find_col(df, CPU_FREQ_LIMIT)
        fl = _arr(df, fl_col)
        if fl is not None:
            lim = _nanmed(fl[sus])
            _put(out, "freq_limit_utilisation_pct", None if not lim else 100.0 * sus_c / lim, "%")
        _put(out, "core_clock_spread_mhz", _core_spread(df, CORE_CLOCK_RE, sus), "MHz")

    if tctl is not None:
        _put(out, "tctl_max_c", _nanmax(tctl[mask]), f"{DEG}C")
        sus_t = _nanmed(tctl[sus])
        _put(out, "tctl_sustained_c", sus_t, f"{DEG}C")
        if ambient_c is not None and sus_t is not None:
            _put(out, "tctl_delta_ambient_c", sus_t - ambient_c, f"{DEG}C")
        p95 = tctl[mask][np.isfinite(tctl[mask])]
        _put(out, "tjmax_headroom_c", 100.0 - float(np.percentile(p95, 95)) if p95.size else None, f"{DEG}C")
        _put(out, "core_temp_spread_c", _core_spread(df, CORE_TEMP_RE, sus), f"{DEG}C")
        if ambient_c is not None and thermal is not None:
            free = mask & (thermal < 98.0)
            if free.sum() > 0.5 * mask.sum():
                pw = _nanmed(p[free])
                tc = _nanmed(tctl[free])
                if pw and tc is not None:
                    _put(out, "thermal_resistance_c_per_w", (tc - ambient_c) / pw, f"{DEG}C/W")

    if thermal is not None and mask.any():
        _put(out, "cpu_thermal_limit_pct", 100.0 * np.count_nonzero(thermal[mask] >= 98.0) / int(mask.sum()), "%")

    vrm = _arr(df, find_col(df, CPU_VRM, CPU_VRM_RE))
    if vrm is not None:
        _put(out, "vrm_max_c", _nanmax(vrm[mask]), f"{DEG}C")
    fan = _arr(df, CPU_FAN) if find_col(df, CPU_FAN) else None
    if fan is not None:
        _put(out, "cpu_fan_max_rpm", _nanmax(fan[mask]), "RPM")
        _put(out, "cpu_fan_sustained_rpm", _nanmed(fan[sus]), "RPM")
    return out


def _core_spread(df: pd.DataFrame, regex: str, idx: np.ndarray) -> float | None:
    """Median over idx of (max - min) across per-core columns."""
    cols = find_cols(df, regex)
    if len(cols) < 2 or idx.size == 0:
        return None
    m = df[cols].to_numpy(dtype=float)[idx]
    spread = np.nanmax(m, axis=1) - np.nanmin(m, axis=1)
    return _nanmed(spread)


# ---- GPU metrics --------------------------------------------------------------------------------
def hot_delta(df: pd.DataFrame) -> float | None:
    """Median (hot spot - GPU temperature) while the GPU is loaded."""
    try:
        if not (find_col(df, GPU_HOTSPOT) and find_col(df, GPU_TEMP)):
            return None
        mask = loaded_mask(df, GPU_POWER)
        if mask is None:
            return None
        d = (_arr(df, GPU_HOTSPOT) - _arr(df, GPU_TEMP))[mask]
        return _nanmed(d)
    except Exception:  # noqa: BLE001
        return None


def compute_gpu_metrics(df: pd.DataFrame, ambient_c: float | None = None) -> dict[str, tuple[float, str]]:
    ctx = _load_ctx(df, GPU_POWER)
    if ctx is None:
        return {}
    t, mask, lp, sus, start = ctx
    p = _arr(df, GPU_POWER)
    out: dict[str, tuple[float, str]] = {}
    sus_p = _nanmed(p[sus])
    _put(out, "gpu_sustained_power_w", sus_p, "W")
    _put(out, "gpu_burst_power_w", _nanmean(p[lp[t[lp] - t[start] < 30.0]]), "W")
    clk = _arr(df, GPU_CLOCK) if find_col(df, GPU_CLOCK) else None
    if clk is not None:
        burst_c = _nanmean(clk[lp[t[lp] - t[start] < 30.0]])
        sus_c = _nanmed(clk[sus])
        _put(out, "gpu_burst_clock_mhz", burst_c, "MHz")
        _put(out, "gpu_sustained_clock_mhz", sus_c, "MHz")
        _put(out, "gpu_sustained_burst_clock_ratio", _ratio(sus_c, burst_c), "ratio")
    for name, col, unit in (("gpu_temp_max_c", GPU_TEMP, f"{DEG}C"), ("gpu_hotspot_max_c", GPU_HOTSPOT, f"{DEG}C"),
                            ("gpu_mem_junction_max_c", GPU_MEMJ, f"{DEG}C"), ("gpu_fan_max_rpm", GPU_FAN, "RPM")):
        if find_col(df, col):
            _put(out, name, _nanmax(_arr(df, col)[mask]), unit)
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
    _put(out, "gpu_hotspot_delta_c", hot_delta(df), f"{DEG}C")
    gfan = _arr(df, GPU_FAN) if find_col(df, GPU_FAN) else None
    if gfan is not None:
        _put(out, "gpu_fan_sustained_rpm", _nanmed(gfan[sus]), "RPM")
    n = int(mask.sum())
    for col in df.columns:
        m = GPU_LIMIT_RE.match(str(col))
        if m and df[col].notna().any():
            share = 100.0 * np.count_nonzero(_flag(_arr(df, col))[mask]) / n
            _put(out, f"gpu_limit_share_{_slug(m.group(1))}_pct", share, "%")
    return out


# ---- game benchmark -----------------------------------------------------------------------------
PRESENTMON_COLS = PM_FPS_COLS + PM_FRAME_TIME_COLS + GPU_BUSY_COLS
FROZEN_MIN_SAMPLES = 5


def presentmon_frozen(df: pd.DataFrame, min_samples: int = FROZEN_MIN_SAMPLES) -> np.ndarray:
    """True where HWiNFO's PresentMon readings stopped updating (it then repeats the last value, e.g.
    after losing the game's process). A run of >= ``min_samples`` identical FPS values - and identical
    GPU Busy, when logged, which varies even under a frame cap - counts as frozen."""
    n = len(df)
    out = np.zeros(n, dtype=bool)
    fcol = find_col(df, PM_FPS_COLS)
    if fcol is None or n < 2:
        return out
    same = np.ones(n - 1, dtype=bool)
    for col in (fcol, find_col(df, GPU_BUSY_COLS)):
        if col is None:
            continue
        a = _arr(df, col)
        same &= np.isfinite(a[1:]) & (a[1:] == a[:-1])
    # same[i] -> sample i+1 repeats sample i; a frozen run covers its first sample too
    i = 0
    while i < n - 1:
        if not same[i]:
            i += 1
            continue
        j = i
        while j < n - 1 and same[j]:
            j += 1
        if j - i + 1 >= min_samples:  # samples i..j are identical
            out[i:j + 1] = True
        i = j
    return out


def clean_presentmon(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with frozen PresentMon readings set to NaN (``df`` itself if nothing is frozen)."""
    frozen = presentmon_frozen(df)
    if not frozen.any():
        return df
    out = df.copy()
    for col in PRESENTMON_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").mask(frozen)
    return out


def _merged(df: pd.DataFrame, rtss_col: str, pm_cols: tuple[str, ...]) -> np.ndarray | None:
    """RTSS value where RTSS had one, else the (non-frozen) PresentMon value; None without either."""
    rt = _arr(df, rtss_col) if find_col(df, rtss_col) else None
    pm_col = find_col(df, pm_cols)
    pm = _arr(clean_presentmon(df), pm_col) if pm_col else None
    if rt is None:
        return pm
    if pm is None:
        return rt
    return np.where(np.isfinite(rt), rt, pm)


def frame_rate(df: pd.DataFrame) -> np.ndarray | None:
    """Per-sample FPS: RTSS first, PresentMon fallback (frozen PresentMon samples are NaN)."""
    return _merged(df, RTSS_FPS, PM_FPS_COLS)


def frame_time(df: pd.DataFrame) -> np.ndarray | None:
    return _merged(df, RTSS_FRAME_TIME, PM_FRAME_TIME_COLS)


def rtss_mask(df: pd.DataFrame) -> np.ndarray:
    a = _arr(df, RTSS_FPS) if RTSS_FPS in df.columns else None
    return np.zeros(len(df), dtype=bool) if a is None else np.isfinite(a) & (a > 0)


FPS_MIN_GPU_LOAD_PCT = 50.0  # frame rates below this GPU load are loading screens / launchers
FPS_MIN_VALID_FRAC = 0.25    # report FPS only when at least a quarter of the benchmark samples have a frame rate


def compute_game_metrics(df: pd.DataFrame, mask: np.ndarray,
                         ambient_c: float | None = None) -> dict[str, tuple[float, str]]:
    """Frame-rate, CPU and GPU metrics over the samples selected by ``mask`` (benchmark segments).

    CPU/GPU metrics reuse ``compute_cpu_metrics`` / ``compute_gpu_metrics`` on the masked sub-frame
    (``t_s`` kept, so burst/sustained windows use the real timestamps; with several segments the
    rows are simply concatenated). Frame metrics need RTSS or PresentMon columns and are skipped without them.
    """
    out: dict[str, tuple[float, str]] = {}
    mask = np.asarray(mask, dtype=bool)
    if df is None or len(df) != mask.size or int(mask.sum()) < 3:
        return out
    sub = df[mask].reset_index(drop=True)
    t = _arr(df, T_COL)
    if t is not None and len(t) > 1:
        dt = float(np.nanmedian(np.diff(t)))
        edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
        _put(out, "bench_segments", float(np.count_nonzero(edges == 1)), "")
        _put(out, "bench_duration_s", float(mask.sum()) * dt if np.isfinite(dt) else None, "s")

    rt = rtss_mask(df)
    if rt[mask].any():
        _put(out, "fps_rtss_pct", 100.0 * float(rt[mask].mean()), "%")
    if find_col(df, PM_FPS_COLS):
        missing = (presentmon_frozen(df) & ~rt)[mask]  # frozen PresentMon and no RTSS to cover it
        _put(out, "fps_frozen_pct", 100.0 * float(missing.mean()) if missing.size else None, "%")
    fr, ftm = frame_rate(df), frame_time(df)
    # loading screens between benchmark scenes render hundreds of FPS at low GPU load: not game frames
    gl_col = find_col(df, GPU_LOAD, GPU_LOAD_RE)
    fmask = mask & (np.nan_to_num(_arr(df, gl_col), nan=100.0) >= FPS_MIN_GPU_LOAD_PCT) if gl_col else mask
    if fr is not None:
        f = fr[fmask]
        n_frames = f.size
        f = f[np.isfinite(f) & (f > 0)]
        # with most samples missing (frozen PresentMon, no RTSS) the rest is not a fair average
        if f.size and f.size >= FPS_MIN_VALID_FRAC * n_frames:
            _put(out, "fps_avg", float(f.mean()), "FPS")
            _put(out, "fps_1pct_low", float(np.percentile(f, 1)), "FPS")
            if ftm is None:
                _put(out, "frametime_p99_ms", float(np.percentile(1000.0 / f, 99)), "ms")
    if ftm is not None:
        ft = ftm[fmask]
        ft = ft[np.isfinite(ft) & (ft > 0)]
        if ft.size:
            _put(out, "frametime_p99_ms", float(np.percentile(ft, 99)), "ms")
    # GPU-bound share needs PresentMon's own frame time + GPU Busy (RTSS has no GPU Busy)
    pmc = clean_presentmon(df)
    pm_ft, bcol = find_col(pmc, PM_FRAME_TIME_COLS), find_col(pmc, GPU_BUSY_COLS)
    if pm_ft and bcol:
        ft, gb = _arr(pmc, pm_ft)[mask], _arr(pmc, bcol)[mask]
        ok = np.isfinite(ft) & np.isfinite(gb) & (ft > 0)
        if ok.any():
            _put(out, "gpu_bound_pct", float(100.0 * np.mean(gb[ok] >= 0.9 * ft[ok])), "%")

    out.update(compute_cpu_metrics(sub, ambient_c))
    out.update(compute_gpu_metrics(sub, ambient_c))
    return out


# ---- idle / cooldown ----------------------------------------------------------------------------
def compute_idle_metrics(df: pd.DataFrame) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    if len(df) == 0:
        return out
    tctl = _arr(df, find_col(df, CPU_TCTL))
    if tctl is not None:
        _put(out, "idle_tctl_c", _nanmed(tctl), f"{DEG}C")
    if find_col(df, CPU_POWER):
        _put(out, "idle_package_power_w", _nanmed(_arr(df, CPU_POWER)), "W")
    if find_col(df, GPU_TEMP):
        _put(out, "idle_gpu_temp_c", _nanmed(_arr(df, GPU_TEMP)), f"{DEG}C")
    return out


def compute_cooldown_metrics(df: pd.DataFrame, idle_tctl: float | None) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    t = _t(df)
    tctl = _arr(df, find_col(df, CPU_TCTL))
    if t is None or tctl is None or idle_tctl is None:
        return out
    sm = pd.Series(tctl).rolling(3, min_periods=1).median().to_numpy()
    start_c = _nanmed(tctl[:3])
    if start_c is None:
        return out
    _put(out, "cooldown_start_tctl_c", start_c, f"{DEG}C")
    _put(out, "cooldown_final_delta_c", float(sm[-1] - idle_tctl), f"{DEG}C")
    if start_c > idle_tctl:
        target = start_c - 0.632 * (start_c - idle_tctl)
        hit = np.flatnonzero(sm <= target)
        if hit.size:
            _put(out, "cooldown_tau_s", float(t[hit[0]] - t[0]), "s")
    return out


# ---- live: events -------------------------------------------------------------------------------
def _load_start_index(p: np.ndarray, t: np.ndarray) -> int | None:
    """First sample of a load: power >= baseline + 15 W for 2 consecutive samples.

    Baseline = min of the first 3 samples, so logs that begin mid-load still work."""
    head = p[:3][np.isfinite(p[:3])]
    if head.size == 0:
        return None
    base = float(head.min())
    up = np.nan_to_num(p, nan=-np.inf) >= base + 15.0
    both = up[:-1] & up[1:]
    if both.any():
        return int(np.argmax(both))
    # Already loaded from the first sample (the load ramped before HWiNFO's first poll):
    # after 10 s with no rise, treat the first sample at >= 50% of peak power as the start.
    if t[-1] - t[0] >= 10.0 and np.isfinite(p).any():
        loaded = np.flatnonzero(np.nan_to_num(p, nan=-np.inf) >= 0.5 * np.nanmax(p))
        return int(loaded[0]) if loaded.size else None
    return None


def _first_hit(a: np.ndarray, start: int, limit: float) -> int | None:
    hit = np.flatnonzero(a[start:] >= limit)
    return start + int(hit[0]) if hit.size else None


def detect_events(df: pd.DataFrame, state: dict) -> list[tuple[float, str, str]]:
    """New (t_s, kind, message) events since the previous call; ``state`` makes each fire once."""
    fired: set[str] = state.setdefault("fired", set())
    t = _t(df)
    gpu_load = state.get("kind") == "furmark"  # GPU tests: start/end from GPU power, not CPU
    power_col = GPU_POWER if gpu_load else CPU_POWER
    plabel = "GPU power" if gpu_load else "package power"
    p = _arr(df, power_col) if find_col(df, power_col) else None
    if t is None or p is None or len(fired) >= 5:
        return []
    events: list[tuple[float, str, str]] = []
    cfg = _cfg(state.get("cfg"))
    lim = cfg["limit_pct"]

    if "load_start" not in fired:
        s = _load_start_index(p, t)
        if s is None:
            return events
        state["start_idx"], state["t0"] = s, float(t[s])
        fired.add("load_start")
        events.append((float(t[s]), "load_start",
                       f"Load started at {_fmt_mmss(t[s])} - {plabel} {p[0]:.0f} -> {p[min(s + 1, len(p) - 1)]:.0f} W"))
    s, t0 = state["start_idx"], state["t0"]
    rel = lambda i: _fmt_mmss(t[i] - t0)  # noqa: E731

    # CPU-limit events always quote CPU package power, also during GPU tests.
    cp = _arr(df, CPU_POWER) if find_col(df, CPU_POWER) else p

    def p_before(i: int, back_s: float = 30.0) -> float | None:
        j = max(s, int(np.searchsorted(t, t[i] - back_s)))
        return _nanmed(cp[j:i + 1]) if j < i else _nanmed(cp[max(s, i - 1):i + 1])

    if "thermal_limit" not in fired:
        th = _arr(df, LIMITERS["thermal"]) if find_col(df, LIMITERS["thermal"]) else None
        i = None if th is None else _first_hit(th, s, lim)
        if i is not None:
            fired.add("thermal_limit")
            tc = _arr(df, find_col(df, CPU_TCTL))
            tmsg = f" - Tctl {tc[i]:.0f} {DEG}C" if tc is not None and np.isfinite(tc[i]) else ""
            events.append((float(t[i]), "thermal_limit",
                           f"Thermal limit reached at {rel(i)} into load{tmsg}, package power {cp[i]:.0f} W"))
    if "stapm_engaged" not in fired:
        st = _arr(df, LIMITERS["stapm"]) if find_col(df, LIMITERS["stapm"]) else None
        i = None if st is None else _first_hit(st, s, cfg["stapm_pct"])
        if i is not None:
            fired.add("stapm_engaged")
            state["stapm_t"] = float(t[i])
            after = _nanmed(cp[i:min(len(cp), i + 3)])
            events.append((float(t[i]), "stapm_engaged",
                           f"STAPM engaged at {rel(i)} - package power {p_before(i):.0f} -> {after:.0f} W"))
    if "steady_state" not in fired:
        msg = (_gpu_steady(df, t, cfg) if gpu_load
               else _cpu_steady(df, t, p, cfg, float(t[-1] - t0), state.get("stapm_t")))
        if msg:
            fired.add("steady_state")
            events.append((float(t[-1]), "steady_state", f"Steady state reached at {rel(len(t) - 1)} - {msg}"))
    if "load_end" not in fired and t[-1] - t0 > 30.0:
        # Prefer CPU usage: power can legitimately halve under load (e.g. STAPM cutting 75 -> 36 W).
        usage = _arr(df, CPU_USAGE) if find_col(df, CPU_USAGE) and not gpu_load else None
        i = _usage_end_index(t, usage, s) if usage is not None else _load_end_index(t, p, s)
        if i is not None:
            fired.add("load_end")
            events.append((float(t[i]), "load_end", f"Load ended at {rel(i)} - " + ("CPU usage fell below 50%" if usage is not None else f"{plabel} fell below 50% of peak")))
    return events


def _usage_end_index(t: np.ndarray, usage: np.ndarray, s: int) -> int | None:
    """Start of a trailing run (>= 5 s) with Total CPU Usage below 50%."""
    low = np.nan_to_num(usage[s:], nan=100.0) < 50.0
    if not low.size or not low[-1]:
        return None
    run = len(low) - int(np.argmax(~low[::-1])) if not low.all() else 0
    i = s + run
    return i if i < len(t) and t[-1] - t[i] >= 5.0 else None


def _load_end_index(t: np.ndarray, p: np.ndarray, s: int) -> int | None:
    """Start of a trailing run (>= 5 s) with power < 50% of the peak since load start."""
    seg = p[s:]
    if not np.isfinite(seg).any():
        return None
    low = np.nan_to_num(seg, nan=np.inf) < 0.5 * np.nanmax(seg)
    if not low[-1]:
        return None
    run = len(low) - int(np.argmax(~low[::-1])) if not low.all() else 0
    i = s + run
    return i if i < len(t) and t[-1] - t[i] >= 5.0 else None


# ---- live: stop rules ---------------------------------------------------------------------------
def _stapm_ok(df: pd.DataFrame, t: np.ndarray, cfg: dict, load_elapsed: float, stapm_t: float | None = None) -> tuple[bool, str]:
    col = find_col(df, LIMITERS["stapm"])
    if col is not None:
        a = _arr(df, col)
        i0, covered = _window(t, cfg["stapm_hold_s"])
        if covered and np.mean(np.nan_to_num(a[i0:]) >= cfg["stapm_pct"]) >= cfg["stapm_hold_frac"]:
            return True, f"STAPM engaged for {cfg['stapm_hold_s'] / 60:.0f} min"
    if load_elapsed >= cfg["no_stapm_after_s"]:
        return True, f"{load_elapsed / 60:.0f} min without sustained STAPM"
    return False, ""


def _cpu_steady(df: pd.DataFrame, t: np.ndarray, p: np.ndarray, cfg: dict, load_elapsed: float,
                stapm_t: float | None = None) -> str:
    """Reason string if CPU stop-rule stability conditions hold now, else ''."""
    if load_elapsed < cfg["window_s"]:
        return ""
    ok, why = _stapm_ok(df, t, cfg, load_elapsed, stapm_t)
    if not ok:
        return ""
    i0, covered = _window(t, cfg["window_s"])
    tctl = _arr(df, find_col(df, CPU_TCTL))
    if not covered or tctl is None:
        return ""
    if not _power_stable(t[i0:], p[i0:], cfg["power_tol"]):
        return ""
    if not _slope_ok(t[i0:], tctl[i0:], cfg["slope_max_c_per_min"]):
        return ""
    return f"{why}, power within {cfg['power_tol'] * 100:.0f}%, Tctl slope {slope_per_min(t[i0:], tctl[i0:]):+.2f} {DEG}C/min"


def _gpu_steady(df: pd.DataFrame, t: np.ndarray, cfg: dict) -> str:
    p = _arr(df, GPU_POWER) if find_col(df, GPU_POWER) else None
    temps = [_arr(df, c) for c in (GPU_TEMP, GPU_HOTSPOT) if find_col(df, c)]
    if p is None or not temps:
        return ""
    i0, covered = _window(t, cfg["window_s"])
    if not covered or not _power_stable(t[i0:], p[i0:], cfg["power_tol"]):
        return ""
    if not all(_slope_ok(t[i0:], a[i0:], cfg["slope_max_c_per_min"]) for a in temps):
        return ""
    return f"GPU power within {cfg['power_tol'] * 100:.0f}% and temperatures flat (< {cfg['slope_max_c_per_min']} {DEG}C/min)"


def should_stop(df: pd.DataFrame, kind: str, cfg: dict | None, elapsed_s: float) -> tuple[bool, str]:
    """Adaptive stop rules (DESIGN section 2). ``elapsed_s`` = seconds since the load was started."""
    if kind not in ("prime95", "furmark"):
        return False, ""
    c = _cfg(cfg)
    lo, hi = c[f"{kind}_min_s"], c[f"{kind}_max_s"]
    if elapsed_s >= hi:
        return True, f"maximum duration {hi / 60:.0f} min reached"
    t = _t(df)
    if elapsed_s < lo or t is None:
        return False, ""
    if kind == "prime95":
        p = _arr(df, CPU_POWER) if find_col(df, CPU_POWER) else None
        why = "" if p is None else _cpu_steady(df, t, p, c, elapsed_s)
    else:
        why = _gpu_steady(df, t, c)
    return (True, why) if why else (False, "")


def idle_settled(df: pd.DataFrame, cfg: dict | None = None) -> bool:
    c = _cfg(cfg)
    t = _t(df)
    tctl = _arr(df, find_col(df, CPU_TCTL))
    p = _arr(df, CPU_POWER) if find_col(df, CPU_POWER) else None
    if t is None or tctl is None or p is None or t[-1] - t[0] < c["idle_min_s"]:
        return False
    i0, covered = _window(t, c["idle_slope_window_s"])
    if not covered:
        return False
    pw = p[i0:]
    pw = pw[np.isfinite(pw)]
    if pw.size < 3 or pw.mean() <= 0 or pw.std() / pw.mean() >= c["idle_power_cv_max"]:
        return False
    return _slope_ok(t[i0:], tctl[i0:], c["idle_slope_max_c_per_min"])


def cooled_down(df: pd.DataFrame, idle_tctl: float | None, cfg: dict | None = None) -> bool:
    c = _cfg(cfg)
    t = _t(df)
    tctl = _arr(df, find_col(df, CPU_TCTL))
    if t is None or tctl is None or idle_tctl is None:
        return False
    i0 = int(np.searchsorted(t, t[-1] - 6.0))
    cur = _nanmed(tctl[i0:])
    return cur is not None and cur <= idle_tctl + c["cooldown_margin_c"]


# ---- live: throttle alerts ----------------------------------------------------------------------
from dataclasses import dataclass  # noqa: E402

_ALERT_FRAC = 0.6
_LEVEL_RANK = {"info": 0, "limited": 1, "throttle": 2}


@dataclass(frozen=True)
class Alert:
    domain: str      # "cpu" | "gpu"
    kind: str        # "cpu_thermal" | "cpu_stapm" | "cpu_power" | "gpu_thermal" | "gpu_power" | "gpu_voltage"
    level: str       # "throttle" (red) | "limited" (amber) | "info"
    title: str
    detail: str
    since_s: float   # t_s at which the current continuous episode started


EPISODE_LOOKBACK_S = 3600.0


def _episode(cond: np.ndarray, t: np.ndarray, ws: int = 0) -> tuple[float, float] | None:
    """(since_s, duration_s) if cond holds in >= 60% of the window ``cond[ws:]`` and in the latest
    sample. The episode start is searched over the whole (longer) history in ``cond``."""
    if cond.size == 0 or not cond[-1] or cond[ws:].mean() < _ALERT_FRAC:
        return None
    run = cond.size if cond.all() else int(np.argmax(~cond[::-1]))  # length of trailing True run
    since = float(t[cond.size - run])
    return since, float(t[-1] - since)


def _last(a: np.ndarray | None) -> float | None:
    if a is None or a.size == 0 or not np.isfinite(a[-1]):
        return None
    return float(a[-1])


def _join(parts: list[str | None]) -> str:
    return ", ".join(p for p in parts if p)


def _dur(d: float) -> str:
    return f"{d:.0f} s" if d >= 1 else "<1 s"


CPU_BUSY_USAGE_PCT = 25.0  # below this total CPU usage a pegged STAPM value is not throttling anything


def throttle_status(df: pd.DataFrame, window_s: float = 5.0, cfg: dict | None = None) -> list[Alert]:
    """Active throttle/limit alerts over the last ``window_s`` seconds (see DESIGN 3.10). Never raises."""
    try:
        return _throttle_status(df, window_s, cfg)
    except Exception:  # noqa: BLE001 - live UI must not die on odd data
        return []


def _throttle_status(df: pd.DataFrame, window_s: float, cfg: dict | None) -> list[Alert]:
    if df is None or len(df) == 0 or T_COL not in df.columns:
        return []
    c = _cfg(cfg)
    t_all = pd.to_numeric(df[T_COL], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(t_all[-1]):
        return []
    # Rules are judged on the last window_s; episode starts are traced back up to 1 h.
    j0 = int(np.searchsorted(t_all, t_all[-1] - EPISODE_LOOKBACK_S))
    w = df.iloc[j0:]
    t = t_all[j0:]
    ws = int(np.searchsorted(t, t[-1] - window_s))
    cols = set(w.columns)

    def arr(name: str | tuple[str, ...] | None) -> np.ndarray | None:
        names = (name,) if isinstance(name, str) else (name or ())
        for n in names:
            if n in cols:
                return pd.to_numeric(w[n], errors="coerce").to_numpy(dtype=float)
        return None

    def ge(a: np.ndarray | None, thr: float) -> np.ndarray | None:
        return None if a is None else np.nan_to_num(a, nan=-np.inf) >= thr

    def flag(name: str | tuple[str, ...]) -> np.ndarray | None:
        a = arr(name)
        return None if a is None else np.nan_to_num(a, nan=0.0) > 0.5

    out: list[Alert] = []

    def _episode_w(cond: np.ndarray) -> tuple[float, float] | None:
        return _episode(cond, t, ws)
    clk, cpw = arr(CPU_CLOCK), arr(CPU_POWER)
    tctl = arr(CPU_TCTL)
    cpw_last = _last(cpw)

    def add(domain: str, kind: str, level: str, title: str, ep: tuple[float, float], detail: str) -> None:
        out.append(Alert(domain, kind, level, title, f"{detail} for {_dur(ep[1])}" if detail else f"for {_dur(ep[1])}", ep[0]))

    # -- CPU
    th = arr(LIMITERS["thermal"])
    if th is not None and (ep := _episode_w(ge(th, c["limit_pct"]))):
        add("cpu", "cpu_thermal", "throttle", "CPU thermal throttling", ep,
            _join([f"Tctl {_last(tctl):.1f} {DEG}C at TjMax" if _last(tctl) is not None else None,
                   f"clock {_last(clk):.0f} MHz" if _last(clk) is not None else None,
                   f"{cpw_last:.0f} W" if cpw_last is not None else None]))
    st = arr(LIMITERS["stapm"])
    # STAPM is a slow skin-temperature budget: it stays pegged for minutes after a heavy load ends, while
    # the CPU idles. It only throttles when the CPU wants work done, so require CPU load (usage, else power).
    usage = arr(CPU_USAGE)
    cpu_busy = ge(usage, CPU_BUSY_USAGE_PCT) if usage is not None else ge(cpw, 20.0)
    st_on = ge(st, c["stapm_pct"])
    if st_on is not None and cpu_busy is not None:
        st_on = st_on & cpu_busy
    if st_on is not None and (ep := _episode_w(st_on)):
        add("cpu", "cpu_stapm", "throttle", "CPU skin-temperature limit (STAPM)", ep,
            _join([f"STAPM {_last(st):.1f}%" if _last(st) is not None else None,
                   f"{cpw_last:.0f} W" if cpw_last is not None else None]))
    if cpw is not None and cpw_last is not None and cpw_last >= 20.0:
        names = {"ppt_fast": "PPT FAST", "ppt_slow": "PPT SLOW", "tdc": "TDC", "edc": "EDC"}
        masks = {n: ge(arr(LIMITERS[k]), c["limit_pct"]) for k, n in names.items()}
        masks = {n: m for n, m in masks.items() if m is not None}
        if masks:
            anyc = np.logical_or.reduce(list(masks.values())) & ge(cpw, 20.0)
            if ep := _episode_w(anyc):
                active = [n for n, m in masks.items() if m[-1]]
                add("cpu", "cpu_power", "limited", "CPU power/current limited", ep,
                    _join([" + ".join(active), f"clock {_last(clk):.0f} MHz" if _last(clk) is not None else None,
                           f"{cpw_last:.0f} W"]))

    # -- GPU (only when loaded)
    gp, gclk, gtemp, ghot = arr(GPU_POWER), arr(GPU_CLOCK), arr(GPU_TEMP), arr(GPU_HOTSPOT)
    gl_name = next((n for n in w.columns if re.match(GPU_LOAD_RE, str(n))), None)
    gl = arr(gl_name) if gl_name else None
    loaded: np.ndarray | None = None
    for m in (ge(gp, 20.0), ge(gl, 30.0)):
        if m is not None:
            loaded = m if loaded is None else loaded | m

    def gate(m: np.ndarray | None) -> np.ndarray | None:
        return m if m is None or loaded is None else m & loaded

    gdet_t = [f"GPU {_last(gtemp):.0f} {DEG}C" if _last(gtemp) is not None else None,
              f"hot spot {_last(ghot):.0f} {DEG}C" if _last(ghot) is not None else None,
              f"clock {_last(gclk):.0f} MHz" if _last(gclk) is not None else None,
              f"{_last(gp):.0f} W" if _last(gp) is not None else None]
    thm = flag(GPU_PERF_THERMAL)
    hot = ge(ghot, 100.0)
    cands = [m for m in (thm, hot) if m is not None]
    if cands and (ep := _episode_w(gate(np.logical_or.reduce(cands)))):
        add("gpu", "gpu_thermal", "throttle", "GPU thermal throttling", ep, _join(gdet_t))
    pm = flag(GPU_PERF_POWER)
    if pm is not None and (ep := _episode_w(gate(pm))):
        add("gpu", "gpu_power", "limited", "GPU power limited", ep,
            _join([f"{_last(gp):.0f} W" if _last(gp) is not None else None,
                   f"clock {_last(gclk):.0f} MHz" if _last(gclk) is not None else None]))
    vm = [m for m in (flag(n) for n in GPU_PERF_VOLTAGE) if m is not None]
    if vm and (ep := _episode_w(gate(np.logical_or.reduce(vm)))):
        add("gpu", "gpu_voltage", "info", "GPU voltage/reliability limit", ep,
            _join([f"clock {_last(gclk):.0f} MHz" if _last(gclk) is not None else None]))
    return out


def domain_state(alerts: list[Alert], domain: str) -> str:
    """Worst level for ``domain``: "throttle" | "limited" | "ok" (info counts as ok)."""
    rank = max((_LEVEL_RANK.get(a.level, 0) for a in alerts if a.domain == domain and a.level != "info"), default=-1)
    return {2: "throttle", 1: "limited"}.get(rank, "ok")
