"""Incremental detection of a game benchmark inside a recorded game session (DESIGN section 3.12).

Signals: load L = GPU power + CPU package power (rolling median 5 s), ``GPU Core Load [%]`` and, when
logged, the frame rate (``metrics.frame_rate``: RTSS, else PresentMon).

    waiting_for_game --(GPU load >= 40% for 5 s)--> in_game   [event game_detected]
    in_game          --(L >= max(1.15 M, M + 10 W) for 15 s, or FPS >= 30% below menu FPS while GPU
                        load >= 80% for 15 s)-->  benchmark    [event benchmark_start, back-dated]
    in_game          --(game detected *by* the step, >= 45 s into the recording after low load, then heavy load
                        (GPU >= 85%, L >= max(1.4 P, P + 40 W)) for 60 s with no gap > 20 s)--> benchmark
                        [event benchmark_start, dated at the step; P = load before the game appeared]
    benchmark        --(L <= 1.05 M / FPS back near menu FPS / GPU load < 30%, for 20 s)--> in_game
                                                                [event benchmark_end, back-dated]
M is the menu level: median L over the last 30 s outside a benchmark, frozen while a candidate step is
being confirmed. The 20 s end hold bridges loading screens between benchmark scenes (RDR2: 5-11 s).
Frame rates are ignored while GPU load is below 50% (loading screens run at hundreds of FPS).
Manual marks (``mark_start`` / ``mark_end``) override: a manually started segment only ends by
``mark_end`` (or when the GPU goes idle, or ``finalize``).

``detect_offline`` is a whole-recording fallback for the report when the state machine found nothing:
the last long block of heavy load that follows a low-load lead-in.

``update(df)`` is called every tick with the test's growing frame and only processes new rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M

DEFAULT_CFG: dict[str, float] = {
    "smooth_s": 5.0,            # rolling-median window for L / FPS / GPU load
    "detect_load_pct": 40.0,    # GPU load that means "a game is running"
    "detect_hold_s": 5.0,
    "menu_window_s": 30.0,      # menu level = median over this window outside a benchmark
    "menu_min_s": 20.0,         # need this much non-benchmark data in the window before judging
    "bench_ratio": 1.15,        # benchmark start: L >= max(ratio * M, M + delta_w)
    "bench_delta_w": 10.0,
    "bench_hold_s": 15.0,
    "fps_drop": 0.30,           # FPS start trigger: >= 30% below the menu FPS ...
    "fps_gpu_load_pct": 80.0,   # ... while the GPU is this busy
    "fps_recover": 0.15,        # FPS end: back within 15% of the menu FPS
    "end_ratio": 1.05,          # benchmark end: L <= ratio * M
    "end_hold_s": 20.0,         # long enough to bridge loading screens between benchmark scenes
    "end_load_pct": 30.0,       # benchmark end: GPU load below this
    "idle_load_pct": 15.0,      # game closed: GPU load below this ...
    "closed_idle_s": 60.0,      # ... for this long after a benchmark
    "closed_idle_nobench_s": 120.0,  # ... or this long when no benchmark was found
    "tol_s": 3.0,               # a candidate survives gaps up to this long
    "refractory_s": 15.0,       # no new start this soon after a benchmark ended
    "backdate_max_s": 10.0,     # how far a start/end may be moved back to the real step
    # benchmark that starts the moment the game is detected (game loads at low GPU load, then the
    # benchmark is the first heavy scene: RDR2)
    "step_pre_s": 15.0,         # low-load data needed before detection
    "step_min_wait_s": 45.0,    # ... and the game appeared this long after the recording started (it was
                                #     loading at low GPU load); a game that is heavy right after launch has
                                #     a heavy menu, which this rule can't tell from a benchmark
    "step_pre_load_pct": 30.0,  # ... with median GPU load at most this
    "step_heavy_load_pct": 85.0,
    "step_ratio": 1.4,          # heavy: L >= max(ratio * P, P + delta)
    "step_delta_w": 40.0,
    "step_confirm_s": 60.0,     # heavy for this long after detection ...
    "step_gap_s": 20.0,         # ... with no non-heavy gap longer than this
    "step_heavy_frac": 0.7,
}

WAITING, IN_GAME, BENCH = "waiting_for_game", "in_game", "benchmark"


# ---- signals ------------------------------------------------------------------------------------
def _col_arr(df: pd.DataFrame, names, regex: str | None = None) -> np.ndarray | None:
    col = M.find_col(df, names, regex)
    return None if col is None else M._arr(df, col)


def gpu_load_series(df: pd.DataFrame) -> np.ndarray | None:
    """GPU load % per sample; without a load sensor a proxy from GPU power (relative to its running max)."""
    a = _col_arr(df, M.GPU_LOAD, M.GPU_LOAD_RE)
    if a is not None:
        return a
    p = _col_arr(df, M.GPU_POWER)
    if p is None:
        return None
    run_max = np.maximum.accumulate(np.nan_to_num(p, nan=0.0))
    return 100.0 * np.nan_to_num(p, nan=0.0) / np.maximum(run_max, 50.0)


def _signals(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    t = M._arr(df, M.T_COL) if M.T_COL in df.columns else np.arange(n, dtype=float)
    nan = np.full(n, np.nan)
    gp, cp = _col_arr(df, M.GPU_POWER), _col_arr(df, M.CPU_POWER)
    if gp is None and cp is None:
        load = nan
    else:
        gp = nan if gp is None else gp
        cp = nan if cp is None else cp
        load = np.where(np.isfinite(gp) | np.isfinite(cp), np.nan_to_num(gp) + np.nan_to_num(cp), np.nan)
    g = gpu_load_series(df)
    f = M.frame_rate(df)  # RTSS, else non-frozen PresentMon
    if f is not None and g is not None:
        # loading screens and launchers render hundreds of FPS at low GPU load: not game frame rates
        f = np.where(np.nan_to_num(g, nan=100.0) >= M.FPS_MIN_GPU_LOAD_PCT, f, np.nan)
    return t, load, nan if g is None else g, nan if f is None else f


def _med(a: np.ndarray, j: int, i: int) -> float:
    s = a[j:i + 1]
    s = s[np.isfinite(s)]
    return float(np.median(s)) if s.size else float("nan")


class _Run:
    """Tracks a condition that must hold (with short gaps tolerated) for some time."""

    def __init__(self, tol: float) -> None:
        self.tol = tol
        self.start: int | None = None
        self.start_t = 0.0
        self.last_t = 0.0

    def reset(self) -> None:
        self.start = None

    def feed(self, i: int, t: float, cond: bool) -> None:
        if cond:
            if self.start is None:
                self.start, self.start_t = i, t
            self.last_t = t
        elif self.start is not None and t - self.last_t > self.tol:
            self.start = None

    def length(self, t: float) -> float:
        return 0.0 if self.start is None else t - self.start_t


# ---- detector -----------------------------------------------------------------------------------
class GameDetector:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.state: str = WAITING
        self.segments: list[list] = []          # [[start_s, end_s | None], ...]
        self.seg_manual: list[bool] = []        # parallel: a manual mark was involved
        self.game_start_s: float | None = None  # time of the game_detected event
        self.menu_level: float | None = None    # M (W); None until enough menu data
        self.menu_fps: float | None = None
        self._n = 0
        cap = 1024
        self._ls = np.full(cap, np.nan)
        self._fs = np.full(cap, np.nan)
        self._gs = np.full(cap, np.nan)
        self._inb = np.zeros(cap, dtype=bool)
        self._T = self._L = self._G = self._F = np.empty(0)
        tol = self.cfg["tol_s"]
        self._det, self._cp, self._cf, self._el, self._et = (_Run(tol) for _ in range(5))
        self._t_game = 0.0
        self._kind = ""
        self._seg_i0 = 0
        self._mb: float | None = None
        self._fmb: float | None = None
        self._last_end_t = -1e18
        self._last_end_idx = 0
        self._step: dict | None = None  # candidate "benchmark started when the game appeared"

    # -- public API
    def update(self, df: pd.DataFrame) -> list[tuple[float, str, str]]:
        """Process rows added since the previous call; returns new (t_s, kind, message) events."""
        if df is None or len(df) <= self._n:
            return []
        self._T, self._L, self._G, self._F = _signals(df)
        self._ensure(len(self._T))
        ev: list[tuple[float, str, str]] = []
        for i in range(self._n, len(self._T)):
            if np.isfinite(self._T[i]):
                self._sample(i, ev)
        self._n = len(self._T)
        return ev

    def mark_start(self, t_s: float) -> tuple[float, str, str]:
        if self.state == BENCH:
            return (t_s, "info", f"Benchmark start mark at {M._fmt_mmss(t_s)} ignored - already in a benchmark")
        if self.state == WAITING:
            self.state, self.game_start_s, self._t_game = IN_GAME, t_s, t_s
        i0 = self._index_at(t_s)
        self.segments.append([float(t_s), None])
        self.seg_manual.append(True)
        self.state, self._kind, self._seg_i0 = BENCH, "manual", i0
        self._mb, self._fmb = self.menu_level, self.menu_fps
        self._inb[i0:self._n] = True
        self._reset_runs()
        return (float(t_s), "benchmark_start", f"Benchmark started at {M._fmt_mmss(t_s)} (manual)")

    def mark_end(self, t_s: float) -> tuple[float, str, str]:
        if self.state != BENCH:
            return (t_s, "info", f"Benchmark end mark at {M._fmt_mmss(t_s)} ignored - no benchmark running")
        self._close(self._index_at(t_s), float(t_s))
        self.seg_manual[-1] = True
        return (float(t_s), "benchmark_end", f"Benchmark ended at {M._fmt_mmss(t_s)} (manual)")

    def finalize(self, t_s: float, manual: bool = False) -> tuple[float, str, str] | None:
        """Close a still-open segment when the game test ends."""
        if self.state != BENCH:
            return None
        self._close(self._index_at(t_s), float(t_s))
        if manual:
            self.seg_manual[-1] = True
        return (float(t_s), "benchmark_end",
                f"Benchmark ended at {M._fmt_mmss(t_s)} ({'manual' if manual else 'auto'}) - game test ended")

    def game_closed(self, df: pd.DataFrame) -> bool:
        """GPU idle (< 15% load) for 60 s after a benchmark, or for 120 s after the game was detected."""
        if self.state == WAITING or df is None or len(df) < 3:
            return False
        c = self.cfg
        need = c["closed_idle_s"] if self.segments else c["closed_idle_nobench_s"]
        t, _, g, _ = _signals(df)
        if t[-1] - t[0] < need * 0.95:
            return False
        j = int(np.searchsorted(t, t[-1] - need))
        w = g[j:]
        if w.size < 3 or not np.isfinite(w).any():
            return False
        return bool(np.mean(np.nan_to_num(w, nan=100.0) < c["idle_load_pct"]) >= 0.95)

    # -- internals
    def _ensure(self, n: int) -> None:
        if n <= len(self._ls):
            return
        cap = max(n, 2 * len(self._ls))
        for name, fill in (("_ls", np.nan), ("_fs", np.nan), ("_gs", np.nan)):
            old = getattr(self, name)
            new = np.full(cap, fill)
            new[:len(old)] = old
            setattr(self, name, new)
        inb = np.zeros(cap, dtype=bool)
        inb[:len(self._inb)] = self._inb
        self._inb = inb

    def _index_at(self, t_s: float) -> int:
        if self._n == 0:
            return 0
        return min(int(np.searchsorted(self._T[:self._n], t_s)), self._n - 1)

    def _reset_runs(self) -> None:
        for r in (self._det, self._cp, self._cf, self._el, self._et):
            r.reset()

    def _close(self, idx: int, t_end: float) -> None:
        self.segments[-1][1] = t_end
        self._inb[idx:self._n] = False
        self.state, self._kind = IN_GAME, ""
        self._last_end_idx = idx
        self._last_end_t = float(self._T[self._n - 1]) if self._n else t_end
        self._reset_runs()

    def _sample(self, i: int, ev: list) -> None:
        c, T = self.cfg, self._T
        t = float(T[i])
        j = int(np.searchsorted(T, t - c["smooth_s"], side="right"))
        ls, fs, gs = _med(self._L, j, i), _med(self._F, j, i), _med(self._G, j, i)
        self._ls[i], self._fs[i], self._gs[i] = ls, fs, gs
        self._inb[i] = self.state == BENCH
        self._n = i + 1
        if self.state == WAITING:
            self._det.feed(i, t, bool(gs >= c["detect_load_pct"]))
            if self._det.start is not None and self._det.length(t) >= c["detect_hold_s"] - 1e-9:
                t0 = self._det.start_t
                self.state, self.game_start_s, self._t_game = IN_GAME, t0, t0
                self._step = self._step_candidate(self._det.start, t0)
                ev.append((t0, "game_detected",
                           f"Game detected at {M._fmt_mmss(t0)} - GPU load {gs:.0f}%"))
        elif self.state == IN_GAME:
            self._in_game(i, t, ls, fs, gs, ev)
        else:
            self._in_bench(i, t, ls, fs, gs, ev)

    def _update_menu(self, i: int, t: float) -> None:
        c, T = self.cfg, self._T
        j = int(np.searchsorted(T, max(t - c["menu_window_s"], self._t_game)))
        ok = ~self._inb[j:i + 1]
        dt = (T[i] - T[max(i - 20, 0)]) / max(min(i, 20), 1)
        if not dt > 0 or ok.sum() * dt < c["menu_min_s"]:
            return
        ls = self._ls[j:i + 1][ok]
        ls = ls[np.isfinite(ls)]
        if ls.size:
            self.menu_level = float(np.median(ls))
        fs = self._fs[j:i + 1][ok]
        fs = fs[np.isfinite(fs)]
        if fs.size >= 5:
            self.menu_fps = float(np.median(fs))

    def _step_candidate(self, i0: int, t0: float) -> dict | None:
        """Low, steady load before the game was detected -> the detection itself may be the benchmark step."""
        c, T = self.cfg, self._T
        if t0 - float(T[0]) < c["step_min_wait_s"]:
            return None
        j = int(np.searchsorted(T, t0 - 30.0))
        k = int(np.searchsorted(T, t0 - 3.0))
        if k <= j or T[k - 1] - T[j] < c["step_pre_s"] - 1.0:
            return None
        ls, gs = self._ls[j:k], self._gs[j:k]
        ls, gs = ls[np.isfinite(ls)], gs[np.isfinite(gs)]
        if not ls.size or not gs.size or float(np.median(gs)) > c["step_pre_load_pct"]:
            return None
        return {"i0": i0, "t0": t0, "pre": float(np.median(ls)), "last_heavy": t0, "heavy": 0, "n": 0}

    def _step_check(self, i: int, t: float, ls: float, gs: float, ev: list) -> bool:
        st, c = self._step, self.cfg
        if st is None:
            return False
        pre = st["pre"]
        heavy = bool(gs >= c["step_heavy_load_pct"] and ls >= max(c["step_ratio"] * pre, pre + c["step_delta_w"]))
        st["n"] += 1
        st["heavy"] += heavy
        if heavy:
            st["last_heavy"] = t
        if t - st["last_heavy"] > c["step_gap_s"]:   # a real pause: that was a heavy menu, not a benchmark
            self._step = None
            return False
        if t - st["t0"] < c["step_confirm_s"] or st["heavy"] < c["step_heavy_frac"] * st["n"]:
            return False
        j0, t0 = st["i0"], st["t0"]
        self._step = None
        self.segments.append([t0, None])
        self.seg_manual.append(False)
        self.state, self._kind, self._seg_i0 = BENCH, "power", j0
        self.menu_level = self._mb = pre
        self._fmb = None
        self._inb[j0:i + 1] = True
        self._reset_runs()
        ev.append((t0, "benchmark_start",
                   f"Benchmark started at {M._fmt_mmss(t0)} (auto) - load stepped from {pre:.0f} W to "
                   f"{self._ls[i]:.0f} W as the game appeared"))
        return True

    def _in_game(self, i: int, t: float, ls: float, fs: float, gs: float, ev: list) -> None:
        c = self.cfg
        if self._step_check(i, t, ls, gs, ev):
            return
        if self._cp.start is None and self._cf.start is None:
            self._update_menu(i, t)
        m, fm = self.menu_level, self.menu_fps
        if m is None or t - self._last_end_t < c["refractory_s"]:
            return
        thr = max(c["bench_ratio"] * m, m + c["bench_delta_w"])
        self._cp.feed(i, t, bool(ls >= thr))
        if fm:
            self._cf.feed(i, t, bool(fs <= (1.0 - c["fps_drop"]) * fm and gs >= c["fps_gpu_load_pct"]))
        for run, kind in ((self._cp, "power"), (self._cf, "fps")):
            if run.start is not None and run.length(t) >= c["bench_hold_s"] - 1e-9:
                self._start_bench(i, run.start, kind, thr, ev)
                return

    def _start_bench(self, i: int, cand: int, kind: str, thr: float, ev: list) -> None:
        c, T = self.cfg, self._T
        self._step = None
        m, fm = self.menu_level, self.menu_fps
        if kind == "power":
            mid = m + 0.5 * (thr - m)
            pred = lambda k: self._L[k] >= mid  # noqa: E731
        else:
            lim = (1.0 - c["fps_drop"] / 2.0) * fm
            pred = lambda k: self._F[k] <= lim  # noqa: E731
        j0 = cand
        while j0 > self._last_end_idx and T[cand] - T[j0 - 1] <= c["backdate_max_s"] and pred(j0 - 1):
            j0 -= 1
        t0 = float(T[j0])
        self.segments.append([t0, None])
        self.seg_manual.append(False)
        self.state, self._kind, self._seg_i0 = BENCH, kind, j0
        self._mb, self._fmb = m, fm
        self._inb[j0:i + 1] = True
        self._reset_runs()
        why = (f"load {self._ls[i]:.0f} W vs menu {m:.0f} W" if kind == "power"
               else f"FPS {self._fs[i]:.0f} vs menu {fm:.0f}")
        ev.append((t0, "benchmark_start", f"Benchmark started at {M._fmt_mmss(t0)} (auto) - {why}"))

    def _in_bench(self, i: int, t: float, ls: float, fs: float, gs: float, ev: list) -> None:
        c = self.cfg
        self._inb[i] = True
        self._el.feed(i, t, bool(gs < c["end_load_pct"]))
        if self._kind == "power" and self._mb is not None:
            self._et.feed(i, t, bool(ls <= c["end_ratio"] * self._mb))
        elif self._kind == "fps" and self._fmb:
            self._et.feed(i, t, bool(fs >= (1.0 - c["fps_recover"]) * self._fmb))
        for run, kind in ((self._el, "load"), (self._et, self._kind)):
            if run.start is not None and run.length(t) >= c["end_hold_s"] - 1e-9:
                self._end_bench(i, run.start, kind, ev)
                return

    def _end_bench(self, i: int, run_start: int, kind: str, ev: list) -> None:
        c, T = self.cfg, self._T
        i0 = self._seg_i0
        lo = max(i0 + 1, 1)
        if kind == "power":
            bl = _med(self._ls, i0, max(run_start - 1, i0))
            mid = 0.5 * (c["end_ratio"] * self._mb + bl) if np.isfinite(bl) else c["end_ratio"] * self._mb
            pred = lambda k: self._L[k] <= mid  # noqa: E731
            why = "load back at menu level"
        elif kind == "fps":
            bl = _med(self._fs, i0, max(run_start - 1, i0))
            rec = (1.0 - c["fps_recover"]) * self._fmb
            mid = 0.5 * (rec + bl) if np.isfinite(bl) else rec
            pred = lambda k: self._F[k] >= mid  # noqa: E731
            why = "FPS back at menu level"
        else:
            pred = lambda k: self._G[k] < c["end_load_pct"]  # noqa: E731
            why = "GPU went idle"
        j = run_start
        while j > lo and pred(j - 1):
            j -= 1
        t_end = float(T[j])
        manual = self.seg_manual[-1]
        self._close(j, t_end)
        self._last_end_t = float(T[i])
        ev.append((t_end, "benchmark_end",
                   f"Benchmark ended at {M._fmt_mmss(t_end)} ({'manual' if manual else 'auto'}) - {why}"))


# ---- helpers ------------------------------------------------------------------------------------
def benchmark_mask(df: pd.DataFrame, segments: list[list]) -> np.ndarray:
    """Boolean mask of samples inside the segments; an open segment (end None) runs to the end."""
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    if n == 0 or not segments:
        return mask
    t = M._arr(df, M.T_COL) if M.T_COL in df.columns else np.arange(n, dtype=float)
    for s, e in segments:
        mask |= (t >= s) & (t < (np.inf if e is None else e))
    return mask


OFFLINE_CFG: dict[str, float] = {
    "heavy_load_pct": 85.0,     # heavy sample: GPU load >= this ...
    "heavy_power_frac": 0.8,    # ... and load L >= this fraction of the recording's 90th percentile
    "merge_gap_s": 15.0,        # loading screens between scenes (RDR2: 5-11 s; Cyberpunk menu->bench: 18+ s)
    "min_block_s": 30.0,
    "min_after_start_s": 45.0,  # a block this close to the recording start is the game's (heavy) menu
    "lead_in_s": 20.0,          # the block must follow low load (a real step) ...
    "lead_in_load_pct": 50.0,   # ... median GPU load in the lead-in at most this
}


def _rolling_med(a: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(a).rolling(w, center=True, min_periods=1).median().to_numpy()


def detect_offline(df: pd.DataFrame, cfg: dict | None = None) -> list[list]:
    """Whole-recording fallback: the last long heavy block after a low-load lead-in, or []."""
    c = {**OFFLINE_CFG, **(cfg or {})}
    if df is None or len(df) < 10:
        return []
    t, L, g, _f = _signals(df)
    if not np.isfinite(g).any() or not np.isfinite(L).any():
        return []
    gs, ls = _rolling_med(g, 3), _rolling_med(L, 5)
    ref = float(np.nanpercentile(ls, 90))
    heavy = (np.nan_to_num(gs) >= c["heavy_load_pct"]) & (np.nan_to_num(ls) >= c["heavy_power_frac"] * ref)
    blocks: list[list[float]] = []
    start = None
    for k in range(len(t)):
        if heavy[k] and start is None:
            start = k
        if start is not None and (not heavy[k] or k == len(t) - 1):
            end = k if heavy[k] else k - 1
            if blocks and t[start] - blocks[-1][1] <= c["merge_gap_s"]:
                blocks[-1][1] = float(t[end])
            else:
                blocks.append([float(t[start]), float(t[end])])
            start = None
    keep = []
    for b0, b1 in blocks:
        if b1 - b0 < c["min_block_s"] or b0 - float(t[0]) < c["min_after_start_s"]:
            continue
        lead = (t >= b0 - c["lead_in_s"]) & (t < b0 - 1.0)
        lg = gs[lead]
        lg = lg[np.isfinite(lg)]
        if not lg.size or float(np.median(lg)) > c["lead_in_load_pct"]:
            continue
        keep.append([b0, b1])
    if not keep:
        return []
    b0, b1 = keep[-1]
    return [[b0, float(t[-1]) if b1 >= float(t[-1]) else b1 + 1.0]]


def detect_segments(df: pd.DataFrame, cfg: dict | None = None) -> list[list]:
    """Offline detection over a whole recorded frame (the same state machine as live)."""
    det = GameDetector(cfg)
    det.update(df)
    return det.segments
