"""Pure-Python thermal comparison engine between two sessions (limit-aware scoring)."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics as M
from . import report as R
from .storage import DATA_DIR

# key -> (label, direction, deadband)
# direction: "lower_better" | "higher_better" | "neutral"
# deadband: float (absolute) or ("pct", float) (% of |a|)
METRIC_META: dict[str, tuple[str, str, float | tuple[str, float]]] = {
    # CPU
    "cinebench_score": ("Cinebench score", "higher_better", ("pct", 2.0)),
    "thermal_resistance_c_per_w": ("CPU thermal resistance", "lower_better", ("pct", 3.0)),
    "watts_at_tjmax_w": ("Watts at TjMax", "higher_better", ("pct", 2.0)),
    "sustained_power_w": ("CPU sustained power", "higher_better", ("pct", 2.0)),
    "burst_power_w": ("CPU burst power", "neutral", ("pct", 2.0)),
    "sustained_burst_power_ratio": ("CPU sustained/burst power", "neutral", 0.02),
    "sustained_clock_mhz": ("CPU sustained clock", "higher_better", ("pct", 2.0)),
    "burst_clock_mhz": ("CPU burst clock", "neutral", ("pct", 2.0)),
    "clock_p1_mhz": ("CPU 1% low clock", "neutral", ("pct", 2.0)),  # dips between scenes/loads
    "sustained_burst_clock_ratio": ("CPU sustained/burst clock", "neutral", 0.02),
    "clock_per_watt_mhz_per_w": ("CPU clock per watt", "neutral", ("pct", 3.0)),
    "freq_limit_utilisation_pct": ("CPU boost utilisation", "higher_better", 2.0),
    "tctl_sustained_c": ("CPU sustained Tctl", "lower_better", 1.0),
    "tctl_max_c": ("CPU peak Tctl", "lower_better", 1.0),
    "tctl_delta_ambient_c": ("CPU Tctl above ambient", "lower_better", 1.0),
    "tjmax_headroom_c": ("TjMax headroom", "higher_better", 1.0),
    "core_temp_spread_c": ("Core temp spread", "lower_better", 1.0),
    "core_clock_spread_mhz": ("Core clock spread", "neutral", 15.0),
    "vrm_max_c": ("VRM max temp", "lower_better", 1.5),
    "cpu_fan_sustained_rpm": ("CPU fan sustained", "lower_better", ("pct", 5.0)),
    "cpu_fan_max_rpm": ("CPU fan max", "lower_better", ("pct", 5.0)),
    "cpu_thermal_limit_pct": ("CPU time at thermal limit", "lower_better", 3.0),
    "limiter_share_thermal_pct": ("CPU thermal limiter share", "lower_better", 3.0),
    "limiter_share_stapm_pct": ("STAPM limiter share", "neutral", 3.0),
    "limiter_share_ppt_fast_pct": ("PPT FAST limiter share", "neutral", 3.0),
    "limiter_share_ppt_slow_pct": ("PPT SLOW limiter share", "neutral", 3.0),
    "limiter_share_tdc_pct": ("TDC limiter share", "neutral", 3.0),
    "limiter_share_edc_pct": ("EDC limiter share", "neutral", 3.0),
    "time_to_thermal_limit_s": ("Time to thermal limit", "higher_better", 10.0),
    "time_to_stapm_s": ("Time to STAPM", "higher_better", 10.0),
    # GPU
    "gpu_thermal_resistance_c_per_w": ("GPU thermal resistance", "lower_better", ("pct", 3.0)),
    "gpu_sustained_power_w": ("GPU sustained power", "higher_better", ("pct", 2.0)),
    "gpu_burst_power_w": ("GPU burst power", "neutral", ("pct", 2.0)),
    "gpu_sustained_clock_mhz": ("GPU sustained clock", "higher_better", ("pct", 2.0)),
    "gpu_burst_clock_mhz": ("GPU burst clock", "neutral", ("pct", 2.0)),
    "gpu_sustained_burst_clock_ratio": ("GPU sustained/burst clock", "neutral", 0.02),
    "gpu_temp_sustained_c": ("GPU sustained temp", "lower_better", 1.0),
    "gpu_temp_max_c": ("GPU peak temp", "lower_better", 1.0),
    "gpu_hotspot_sustained_c": ("GPU sustained hot spot", "lower_better", 1.5),
    "gpu_hotspot_max_c": ("GPU peak hot spot", "lower_better", 1.5),
    "gpu_hotspot_delta_c": ("GPU hot spot delta", "lower_better", 1.0),
    "gpu_mem_junction_max_c": ("GPU mem junction max", "lower_better", 1.5),
    "gpu_fan_sustained_rpm": ("GPU fan sustained", "lower_better", ("pct", 5.0)),
    "gpu_fan_max_rpm": ("GPU fan max", "lower_better", ("pct", 5.0)),
    "gpu_limit_share_thermal_pct": ("GPU thermal limit share", "lower_better", 3.0),
    "gpu_limit_share_power_pct": ("GPU power limit share", "neutral", 3.0),
    "gpu_limit_share_reliability_voltage_pct": ("GPU voltage limit share", "neutral", 3.0),
    "gpu_limit_share_max_operating_voltage_pct": ("GPU max voltage limit share", "neutral", 3.0),
    "gpu_limit_share_utilization_pct": ("GPU utilization limit share", "neutral", 3.0),
    # Game
    "fps_avg": ("Average FPS", "higher_better", ("pct", 5.0)),
    "fps_1pct_low": ("1% low FPS", "higher_better", ("pct", 5.0)),
    "frametime_p99_ms": ("Frame time p99", "lower_better", ("pct", 5.0)),
    "gpu_bound_pct": ("GPU-bound frames", "neutral", 5.0),
    # Idle & Cooldown
    "idle_tctl_c": ("Idle Tctl", "lower_better", 1.5),
    "idle_package_power_w": ("Idle package power", "neutral", 1.0),
    "idle_gpu_temp_c": ("Idle GPU temp", "lower_better", 1.5),
    "cooldown_start_tctl_c": ("Cooldown start Tctl", "neutral", 1.5),
    "cooldown_tau_s": ("Cooling time constant (τ)", "lower_better", 5.0),
    "cooldown_final_delta_c": ("Cooldown final offset", "lower_better", 1.0),
}

CPU_TEMP_KEYS = {"tctl_sustained_c", "tctl_max_c", "tctl_delta_ambient_c", "tjmax_headroom_c"}
GPU_TEMP_KEYS = {"gpu_temp_sustained_c", "gpu_temp_max_c", "gpu_hotspot_sustained_c", "gpu_hotspot_max_c"}
CPU_PERF_KEYS = {"watts_at_tjmax_w", "sustained_power_w", "sustained_clock_mhz", "clock_p1_mhz", "cinebench_score"}
GPU_PERF_KEYS = {"gpu_sustained_power_w", "gpu_sustained_clock_mhz"}
FPS_KEYS = {"fps_avg", "fps_1pct_low", "frametime_p99_ms"}
# in games the CPU load depends on the scene, so these are shown but not scored
GAME_CPU_REFERENCE = {"clock_p1_mhz", "burst_clock_mhz", "burst_power_w"}
COOLDOWN_BASELINE_KEYS = {"cooldown_tau_s", "cooldown_final_delta_c"}
SYNTHETIC_KINDS = ("cinebench", "prime95", "furmark")
IDLE_MATCH_C = 1.5  # cooldown targets idle Tctl + 3 degC: only comparable with similar idle baselines

HEADLINE_PRIORITY = [
    "watts_at_tjmax_w",
    "thermal_resistance_c_per_w",
    "sustained_power_w",
    "sustained_clock_mhz",
    "cinebench_score",
    "cpu_thermal_limit_pct",
    "tctl_sustained_c",
    "gpu_hotspot_delta_c",
    "gpu_thermal_resistance_c_per_w",
    "gpu_sustained_clock_mhz",
    "gpu_sustained_power_w",
    "gpu_temp_sustained_c",
    "gpu_limit_share_thermal_pct",
    "cooldown_tau_s",
]

_VERDICT_SCORE = {"ok": 0, "limited": 1, "throttle": 2}


@dataclass
class MetricDelta:
    key: str
    label: str
    a: float | None
    b: float | None
    unit: str
    delta: float | None
    pct: float | None
    outcome: str      # improved | regressed | unchanged | neutral | not_comparable
    note: str = ""
    domain: str = "cpu"
    test: str = ""     # display name of the test the delta comes from (headline cards)


@dataclass
class PhaseBreakdown:
    throttle_pct: float          # all throttling: thermal_pct + power_pct
    limited_pct: float
    free_pct: float
    thermal_pct: float = 0.0     # thermal limit (cpu_thermal / gpu_thermal)
    power_pct: float = 0.0       # power-budget throttling (STAPM, power limit) outside the thermal limit


@dataclass
class TestComparison:
    kind: str
    label: str
    occurrence: int
    test_a: R.TestReport | None
    test_b: R.TestReport | None
    breakdown: dict[str, tuple[PhaseBreakdown | None, PhaseBreakdown | None]]
    deltas: list[MetricDelta]
    verdict_a: dict[str, str]
    verdict_b: dict[str, str]
    regime: dict[str, str]


@dataclass
class SessionComparison:
    session_a: R.SessionReport
    session_b: R.SessionReport
    tests: list[TestComparison]
    overall_outcome: str
    domain_outcomes: dict[str, str]
    headline: list[MetricDelta] = field(default_factory=list)
    context_warnings: list[str] = field(default_factory=list)


def _mval(m: dict, key: str) -> tuple[float | None, str]:
    v = m.get(key)
    if v is None:
        return None, ""
    val = v[0] if isinstance(v, (tuple, list)) else v
    unit = v[1] if isinstance(v, (tuple, list)) and len(v) > 1 else ""
    if val is None or val != val:
        return None, unit
    return float(val), unit


def _deadband(a: float, spec: float | tuple[str, float]) -> float:
    if isinstance(spec, tuple) and spec[0] == "pct":
        return abs(a) * (spec[1] / 100.0)
    return float(spec)


def _merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    ordered = sorted(ivs)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _overlap_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    total = 0.0
    for s1, e1 in a:
        for s2, e2 in b:
            lo, hi = max(s1, s2), min(e1, e2)
            if hi > lo:
                total += hi - lo
    return total


def _phase_breakdown(tr: R.TestReport | None, domain: str) -> PhaseBreakdown | None:
    if tr is None or tr.df is None or len(tr.df) < 2 or "t_s" not in tr.df.columns:
        return None
    kind = str(tr.test.get("kind") or "")
    if kind in ("idle", "cooldown"):
        return None
    if domain == "cpu" and kind == "furmark":
        return None
    if domain == "gpu" and kind not in ("furmark", "game"):
        return None

    df = tr.df
    t = M._arr(df, "t_s")
    if t is None or len(t) < 2:
        return None
    dt = float(np.nanmedian(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0

    pcol = M.CPU_POWER if domain == "cpu" else M.GPU_POWER
    mask = M.loaded_mask(df, pcol)
    if mask is None or not mask.any():
        return None

    if kind == "game" and tr.extra.get("analysed_from_s") is not None and tr.extra.get("analysed_to_s") is not None:
        win_start = float(tr.extra["analysed_from_s"])
        win_end = float(tr.extra["analysed_to_s"])
        win_mask = (t >= win_start) & (t <= win_end)
        loaded_s = float(np.count_nonzero(mask & win_mask)) * dt
    else:
        win_start, win_end = float(t[mask][0]), float(t[mask][-1]) + dt
        loaded_s = float(np.count_nonzero(mask)) * dt

    if loaded_s <= 0:
        return None

    def clipped(pred) -> list[tuple[float, float]]:
        raw = []
        for iv in tr.timeline:
            if iv.domain == domain and pred(iv):
                s, e = max(iv.start_s, win_start), min(iv.end_s, win_end)
                if e > s:
                    raw.append((s, e))
        return _merge_intervals(raw)

    def total(ivs: list[tuple[float, float]]) -> float:
        return sum(e - s for s, e in ivs)

    thermal = clipped(lambda iv: iv.level == "throttle" and iv.kind.endswith("_thermal"))
    throttle_all = clipped(lambda iv: iv.level == "throttle")
    limited = clipped(lambda iv: iv.level == "limited")
    th_s, thermal_s = total(throttle_all), total(thermal)
    lim_only_s = max(0.0, total(limited) - _overlap_len(throttle_all, limited))

    th_pct = min(100.0, 100.0 * th_s / loaded_s)
    thermal_pct = min(th_pct, 100.0 * thermal_s / loaded_s)
    lim_pct = min(100.0 - th_pct, 100.0 * lim_only_s / loaded_s)
    free_pct = max(0.0, 100.0 - th_pct - lim_pct)
    return PhaseBreakdown(round(th_pct, 1), round(lim_pct, 1), round(free_pct, 1),
                          round(thermal_pct, 1), round(th_pct - thermal_pct, 1))


def _all_metrics(tr: R.TestReport | None) -> dict[str, tuple[float | None, str, str]]:
    """Return key -> (value, unit, domain) for a TestReport."""
    if tr is None:
        return {}
    out: dict[str, tuple[float | None, str, str]] = {}
    kind = str(tr.test.get("kind") or "")
    for k in tr.cpu_metrics:
        v, u = _mval(tr.cpu_metrics, k)
        out[k] = (v, u, "cpu")
    for k in tr.gpu_metrics:
        v, u = _mval(tr.gpu_metrics, k)
        out[k] = (v, u, "gpu")
    for k, (v, u, _d) in list(out.items()):  # e.g. idle_gpu_temp_c sits in the CPU-side dict
        if "gpu" in k or k in FPS_KEYS:
            out[k] = (v, u, "gpu")
    if kind == "cinebench" and tr.test.get("score") is not None:
        out["cinebench_score"] = (float(tr.test["score"]), "pts", "cpu")
    return out


def _regime(ma: dict, mb: dict, domain: str) -> str:
    key = "cpu_thermal_limit_pct" if domain == "cpu" else "gpu_limit_share_thermal_pct"
    va = ma.get(key, (None,))[0]
    vb = mb.get(key, (None,))[0]
    if va is None or vb is None:
        return "free"
    a_pin, b_pin = va >= 50.0, vb >= 50.0
    if a_pin and b_pin:
        return "at_limit"
    if a_pin != b_pin:
        return "mixed"
    return "free"


def _fps_gate(ta: R.TestReport | None, tb: R.TestReport | None) -> tuple[bool, str]:
    if ta is None or tb is None:
        return True, ""
    reasons: list[str] = []
    for tag, tr in (("run A", ta), ("run B", tb)):
        frz = _mval(tr.gpu_metrics, "fps_frozen_pct")[0]
        if frz is not None and frz > 20.0:
            reasons.append(f"PresentMon frozen {frz:.0f}% in {tag}")
        if tr.extra.get("bench_detected") is False:
            reasons.append(f"no benchmark segment detected in {tag}")
        if _mval(tr.gpu_metrics, "fps_avg")[0] is None:
            reasons.append(f"FPS missing in {tag}")
    if reasons:
        return False, "; ".join(reasons)
    return True, "scene/settings may differ; use the game's built-in benchmark for exact FPS"


def _score_metric(key: str, a: float | None, b: float | None, unit: str, domain: str,
                  regime: str, temp_rose: bool, fps_ok: bool, fps_note: str,
                  kind: str = "", reference_note: str = "") -> MetricDelta:
    label, direction, db_spec = METRIC_META.get(key, (key, "neutral", ("pct", 2.0)))
    delta = (b - a) if (a is not None and b is not None) else None
    pct = (100.0 * delta / abs(a)) if (delta is not None and a != 0) else None
    note = ""

    if key in FPS_KEYS:
        if not fps_ok:
            return MetricDelta(key, label, a, b, unit, delta, pct, "not_comparable", fps_note, domain)
        note = fps_note

    if a is None or b is None or delta is None:
        return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", note, domain)
    if reference_note:
        return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", reference_note, domain)
    if kind == "game" and domain == "cpu" and key in GAME_CPU_REFERENCE:
        return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", "depends on the game scene", domain)
    if key == "time_to_thermal_limit_s" and (regime == "at_limit" or max(a, b) < 30.0):
        return MetricDelta(key, label, a, b, unit, delta, pct, "neutral",
                           "reaches the limit almost at once in both runs", domain)

    # Limit-aware overrides
    if regime == "at_limit":
        if (domain == "cpu" and key in CPU_TEMP_KEYS) or (domain == "gpu" and key in GPU_TEMP_KEYS):
            return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", "at thermal limit (reference only)", domain)
    elif regime == "mixed":
        if (domain == "cpu" and key in CPU_TEMP_KEYS) or (domain == "gpu" and key in GPU_TEMP_KEYS):
            return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", "one run at limit", domain)
    else:  # free
        if key in ("sustained_power_w", "gpu_sustained_power_w") and temp_rose:
            return MetricDelta(key, label, a, b, unit, delta, pct, "neutral",
                               "higher power at higher temperature (power mode?)", domain)

    if direction == "neutral":
        return MetricDelta(key, label, a, b, unit, delta, pct, "neutral", note, domain)

    db = _deadband(a, db_spec)
    if abs(delta) <= db:
        return MetricDelta(key, label, a, b, unit, delta, pct, "unchanged", note, domain)

    improved = (delta < 0) if direction == "lower_better" else (delta > 0)
    return MetricDelta(key, label, a, b, unit, delta, pct, "improved" if improved else "regressed", note, domain)


def _temp_rose(ma: dict, mb: dict, domain: str) -> bool:
    key = "tctl_sustained_c" if domain == "cpu" else "gpu_temp_sustained_c"
    va, vb = ma.get(key, (None,))[0], mb.get(key, (None,))[0]
    return va is not None and vb is not None and (vb - va) > 1.0


def _pair_tests(tests_a: list[R.TestReport], tests_b: list[R.TestReport]) -> list[tuple[str, str, int, R.TestReport | None, R.TestReport | None]]:
    def key_list(tests: list[R.TestReport]) -> list[tuple[tuple[str, str, int], R.TestReport]]:
        counts: dict[tuple[str, str], int] = {}
        last_load = ("start", "", 0)
        out = []
        for tr in tests:
            k = str(tr.test.get("kind") or "")
            lbl = (tr.test.get("label") or "").strip() if k == "game" else ""
            if k == "cooldown":
                key = ("cooldown", f"{last_load[0]}:{last_load[1]}:{last_load[2]}", 0)
            else:
                occ = counts.get((k, lbl), 0)
                counts[(k, lbl)] = occ + 1
                key = (k, lbl, occ)
                last_load = key
            out.append((key, tr))
        return out

    ka, kb = key_list(tests_a), key_list(tests_b)
    map_a = {k: tr for k, tr in ka}
    map_b = {k: tr for k, tr in kb}
    ordered_keys = [k for k, _ in kb] + [k for k, _ in ka if k not in map_b]
    return [(k[0], k[1], k[2], map_a.get(k), map_b.get(k)) for k in ordered_keys]


def _combine_outcomes(items: list[str]) -> str:
    imp = any(x == "improved" for x in items)
    reg = any(x == "regressed" for x in items)
    if imp and reg:
        return "mixed"
    if imp:
        return "improved"
    if reg:
        return "regressed"
    return "unchanged"


def context_warnings(sess_a: dict[str, Any], sess_b: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    pa, pb = sess_a.get("power_plan") or "", sess_b.get("power_plan") or ""
    if pa and pb and pa != pb:
        warnings.append(f"Power plan differs: {pa} (Run A) vs {pb} (Run B).")
    aca, acb = sess_a.get("on_ac"), sess_b.get("on_ac")
    if aca is not None and acb is not None and bool(aca) != bool(acb):
        warnings.append(f"Power source differs: {'AC' if aca else 'Battery'} (Run A) vs {'AC' if acb else 'Battery'} (Run B).")
    aa, ab = sess_a.get("ambient_c"), sess_b.get("ambient_c")
    if (aa is None) != (ab is None):
        warnings.append("Ambient temperature recorded in only one run; thermal resistance cannot be compared for both.")
    elif aa is not None and ab is not None and abs(float(aa) - float(ab)) > 1.5:
        warnings.append(f"Ambient temperature differs by {abs(float(aa) - float(ab)):.1f} °C ({aa:.1f} °C vs {ab:.1f} °C).")
    na, nb = sess_a.get("notes") or "", sess_b.get("notes") or ""
    ma = re.search(r"tests=([^\s;]+)", na)
    mb = re.search(r"tests=([^\s;]+)", nb)
    if ma and mb and ma.group(1) != mb.group(1):
        warnings.append(f"Planned test set differs: {ma.group(1)} vs {mb.group(1)}.")
    return warnings


def compare_reports(rep_a: R.SessionReport, rep_b: R.SessionReport) -> SessionComparison:
    paired = _pair_tests(rep_a.tests, rep_b.tests)
    test_cmps: list[TestComparison] = []
    domain_signals: dict[str, list[str]] = {"cpu": [], "gpu": []}
    all_scored: list[MetricDelta] = []

    idle: dict[str, float | None] = {}
    for tag, rp in (("a", rep_a), ("b", rep_b)):
        it = next((t for t in rp.tests if t.test.get("kind") == "idle"), None)
        idle[tag] = _mval(it.cpu_metrics, "idle_tctl_c")[0] if it is not None else None
    if idle["a"] is None or idle["b"] is None:
        baseline_note = "idle baseline missing in one run"
    elif abs(idle["a"] - idle["b"]) > IDLE_MATCH_C:
        baseline_note = (f"idle Tctl differs ({idle['a']:.0f} vs {idle['b']:.0f} {M.DEG}C), "
                         "so the cooldown targets differ")
    else:
        baseline_note = ""

    for kind, label, occ, ta, tb in paired:
        ma, mb = _all_metrics(ta), _all_metrics(tb)
        after, _sep, rest = label.partition(":") if kind == "cooldown" else ("", "", "")
        after_name = (rest.rpartition(":")[0] or "game") if after == "game" else R.KIND_LABEL.get(after, after)
        if kind == "cooldown":
            test_name = f"Cooldown after {after_name}"
            label = f"after {after_name}"
        else:
            test_name = label or R.KIND_LABEL.get(kind, kind)
        reg = {"cpu": _regime(ma, mb, "cpu"), "gpu": _regime(ma, mb, "gpu")}
        tr_cpu = _temp_rose(ma, mb, "cpu")
        tr_gpu = _temp_rose(ma, mb, "gpu")
        fps_ok, fps_note = _fps_gate(ta, tb) if kind == "game" else (True, "")

        keys = [k for k in METRIC_META if k in ma or k in mb]
        keys += [k for k in sorted(set(ma) | set(mb)) if k not in METRIC_META]
        deltas: list[MetricDelta] = []
        for k in keys:
            va, ua, da = ma.get(k, (None, "", ""))
            vb, ub, db = mb.get(k, (None, "", ""))
            dom = db or da or ("gpu" if k.startswith("gpu_") else "cpu")
            unit = ub or ua
            ref = ""
            if k == "vrm_max_c":
                pa_, pb_ = ma.get("sustained_power_w", (None,))[0], mb.get("sustained_power_w", (None,))[0]
                if pa_ and pb_ and pb_ > pa_ * 1.02:
                    ref = "VRMs run hotter at higher CPU power"
            if k in COOLDOWN_BASELINE_KEYS:
                if baseline_note:
                    ref = baseline_note
                elif after not in ("cinebench", "prime95"):
                    ref = "measured on CPU Tctl after a GPU/game load"
            md = _score_metric(k, va, vb, unit, dom, reg[dom],
                               tr_gpu if dom == "gpu" else tr_cpu, fps_ok, fps_note, kind, ref)
            md.test = test_name
            deltas.append(md)
            if md.outcome in ("improved", "regressed") and k in HEADLINE_PRIORITY:
                domain_signals[dom].append(md.outcome)
                all_scored.append(md)

        va_dict = dict(ta.verdict) if ta else {"cpu": "n/a", "gpu": "n/a"}
        vb_dict = dict(tb.verdict) if tb else {"cpu": "n/a", "gpu": "n/a"}
        for dom in ("cpu", "gpu"):
            la, lb = va_dict.get(dom, "n/a"), vb_dict.get(dom, "n/a")
            if la in _VERDICT_SCORE and lb in _VERDICT_SCORE and la != lb:
                domain_signals[dom].append("improved" if _VERDICT_SCORE[lb] < _VERDICT_SCORE[la] else "regressed")

        bd = {
            "cpu": (_phase_breakdown(ta, "cpu"), _phase_breakdown(tb, "cpu")),
            "gpu": (_phase_breakdown(ta, "gpu"), _phase_breakdown(tb, "gpu")),
        }
        test_cmps.append(TestComparison(kind, label, occ, ta, tb, bd, deltas, va_dict, vb_dict, reg))

    dom_outcomes = {d: _combine_outcomes(domain_signals[d]) for d in ("cpu", "gpu")}
    overall = _combine_outcomes(list(dom_outcomes.values()))

    # Deduplicate headline by key, preferring HEADLINE_PRIORITY order and largest |pct|
    prio_rank = {k: i for i, k in enumerate(HEADLINE_PRIORITY)}
    synth_names = {R.KIND_LABEL.get(k, k) for k in SYNTHETIC_KINDS}

    def rank(d: MetricDelta) -> tuple:
        # repeatable synthetic loads beat games and cooldowns; then the larger change
        return (d.test in synth_names, abs(d.pct or 0.0))

    best_by_key: dict[str, MetricDelta] = {}
    for d in all_scored:
        prev = best_by_key.get(d.key)
        if prev is None or rank(d) > rank(prev):
            best_by_key[d.key] = d
    headline = sorted(best_by_key.values(), key=lambda d: (prio_rank.get(d.key, 99), -abs(d.pct or 0.0)))[:6]

    return SessionComparison(
        session_a=rep_a,
        session_b=rep_b,
        tests=test_cmps,
        overall_outcome=overall,
        domain_outcomes=dom_outcomes,
        headline=headline,
        context_warnings=context_warnings(rep_a.session, rep_b.session),
    )


def compare_sessions(conn: sqlite3.Connection, id_a: int, id_b: int,
                     data_dir: Path = DATA_DIR) -> SessionComparison:
    rep_a = R.analyse_session(conn, id_a, data_dir)
    rep_b = R.analyse_session(conn, id_b, data_dir)
    return compare_reports(rep_a, rep_b)
