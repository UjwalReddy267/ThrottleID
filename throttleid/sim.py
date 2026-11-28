"""Replay a HWiNFO CSV into a shared-memory mapping with HWiNFO's binary layout."""
from __future__ import annotations

import argparse
import csv
import ctypes
import re
import struct
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .hwinfo_sm import HEADER_FMT, READING_FMT, SENSOR_FMT, SIG_VALID, unique_columns

DEFAULT_SIM_MAPPING = r"Local\ThrottleID_SIM"
PAGE_READWRITE = 4
FILE_MAP_ALL_ACCESS = 0xF001F
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileMappingW.argtypes = [
    wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
]
_k32.CreateFileMappingW.restype = wintypes.HANDLE
_k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
_k32.MapViewOfFile.restype = ctypes.c_void_p
_k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
_k32.UnmapViewOfFile.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL

_UNIT_TYPES = {"°C": 1, "V": 2, "RPM": 3, "A": 4, "W": 5, "MHz": 6, "%": 7}
_COL_RE = re.compile(r"^(.*?)(?: \[([^\[\]]*)\])?$", re.S)
_DOUBLES_OFFSET = READING_FMT.size - 32  # the 4 trailing doubles inside a reading element


def split_column(col: str) -> tuple[str, str]:
    """'Core 0 VID [V]' -> ('Core 0 VID', 'V'); no trailing [...] -> (col, '')."""
    m = _COL_RE.match(col)
    return (m.group(1), m.group(2) or "") if m else (col, "")


def _enc(text: str, size: int) -> bytes:
    return text.encode("cp1252", errors="replace")[: size - 1]


def _trim_trailing_empty(cells: list[str]) -> list[str]:
    while cells and cells[-1] == "":
        cells = cells[:-1]
    return cells


def load_log(csv_path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    """Return (raw column names, sensor name per column, float matrix [rows x cols]); Date/Time dropped."""
    path = Path(csv_path)
    with open(path, encoding="windows-1252", newline="") as fh:
        rows = list(csv.reader(fh))
    header = _trim_trailing_empty(rows[0])
    ncols = len(header)
    sensors = (rows[-1] + [""] * ncols)[:ncols]
    body = [(r + [""] * ncols)[:ncols] for r in rows[1:-2]]
    df = pd.DataFrame(body, columns=range(ncols)).iloc[:, 2:]
    df = df.replace({"Yes": "1", "No": "0"}).apply(pd.to_numeric, errors="coerce")
    return header[2:], sensors[2:], df.to_numpy(dtype=float)


# ---- synthetic game trace -----------------------------------------------------------------------
GAME_EXTRA = (  # (column, sensor name) appended to the mapping when game simulation is enabled
    (M.GPU_LOAD, "GPU [#0]: NVIDIA (sim)"),
    (M.PM_FPS_COLS[0], "PresentMon (sim)"),
    (M.PM_FRAME_TIME_COLS[0], "PresentMon (sim)"),
    (M.GPU_BUSY_COLS[0], "PresentMon (sim)"),
)
# phase -> (GPU W, GPU load %, CPU W, FPS or None)
_PHASES = {
    "idle": (15.0, 3.0, 8.0, None),
    "menu": (60.0, 70.0, 30.0, 140.0),
    "hmenu": (125.0, 99.0, 35.0, 140.0),     # heavy uncapped menu: draws MORE than the benchmark
    "dip": (25.0, 20.0, 25.0, None),         # loading screen
    "bench": (110.0, 98.0, 45.0, 80.0),
}
GAME_VARIANTS: dict[str, list[tuple[str, float]]] = {
    "normal": [("idle", 20), ("menu", 60), ("dip", 5), ("bench", 120), ("menu", 30), ("idle", 80)],
    "heavy": [("idle", 20), ("hmenu", 60), ("dip", 5), ("bench", 120), ("hmenu", 30), ("idle", 80)],
    "double": [("idle", 20), ("menu", 60), ("dip", 5), ("bench", 120), ("menu", 40), ("dip", 5),
               ("bench", 90), ("menu", 30), ("idle", 80)],
}
GAME_ROW_S = 2.0  # seconds per trace row (same as the HWiNFO polling the simulator mimics)


def _game_plan(variant: str) -> list[str]:
    plan: list[str] = []
    for kind, dur in GAME_VARIANTS[variant]:
        plan += [kind] * max(1, int(round(dur / GAME_ROW_S)))
    return plan


def game_truth(variant: str = "normal") -> list[list[float]]:
    """True benchmark segments [[start_s, end_s], ...] of a variant (trace time)."""
    out: list[list[float]] = []
    for i, k in enumerate(_game_plan(variant)):
        if k == "bench":
            if out and out[-1][1] == i * GAME_ROW_S:
                out[-1][1] = (i + 1) * GAME_ROW_S
            else:
                out.append([i * GAME_ROW_S, (i + 1) * GAME_ROW_S])
    return out


def _game_matrix(cols: list[str], data: np.ndarray, variant: str, seed: int) -> np.ndarray:
    """Rows (one per GAME_ROW_S) for ``cols`` + GAME_EXTRA columns, derived from the base log."""
    rng = np.random.default_rng(seed)
    cols = list(cols)
    ix = {c: cols.index(c) for c in reversed(cols)}  # first occurrence wins
    p_i = ix.get(M.CPU_POWER)
    idle_row = np.nanmedian(data[:10], axis=0)
    if p_i is not None and np.isfinite(data[:, p_i]).any():
        sel = data[:, p_i] >= 0.9 * np.nanmax(data[:, p_i])
        loaded_row = np.nanmedian(data[sel], axis=0)
        p_idle, p_load = float(idle_row[p_i]), float(loaded_row[p_i])
    else:
        loaded_row, p_idle, p_load = idle_row, 0.0, 1.0
    loaded_row = np.where(np.isnan(loaded_row), idle_row, loaded_row)
    idle_row = np.where(np.isnan(idle_row), loaded_row, idle_row)

    plan = _game_plan(variant)
    n = len(plan)
    par = np.array([_PHASES[k][:3] for k in plan], dtype=float)           # gpu_w, load, cpu_w
    fps = np.array([np.nan if _PHASES[k][3] is None else _PHASES[k][3] for k in plan])
    gpu_w = par[:, 0] + rng.normal(0, 1.5, n)
    load = np.clip(par[:, 1] + rng.normal(0, 1.5, n), 0, 100)
    cpu_w = par[:, 2] + rng.normal(0, 1.0, n)
    fps = fps + rng.normal(0, 3.0, n)
    is_bench = np.array([k == "bench" for k in plan])
    frame_ms = 1000.0 / fps
    busy = frame_ms * np.where(is_bench, rng.normal(0.96, 0.04, n), rng.normal(0.6, 0.08, n))

    level = np.clip((cpu_w - p_idle) / max(p_load - p_idle, 1e-6), 0.0, 1.0)  # CPU-side blend
    rows = idle_row[None, :] + level[:, None] * (loaded_row - idle_row)[None, :]
    glevel = np.clip(gpu_w / 140.0, 0, 1)
    tau = 15  # rows: GPU temperature lags power
    temp = np.empty(n)
    cur = 38.0
    for k in range(n):
        cur += (38.0 + 42.0 * glevel[k] - cur) / tau
        temp[k] = cur

    def put(name: str, v: np.ndarray) -> None:
        if name in ix:
            rows[:, ix[name]] = v

    put(M.CPU_POWER, cpu_w)
    # The base log starts mid-load, so CPU thermals/limits are modelled instead of blended.
    c = np.clip((cpu_w - 8.0) / 77.0, 0.0, 1.0)
    tctl = 38.0 + 55.0 * c + rng.normal(0, 0.5, n)
    put(M.CPU_TCTL[0], tctl)
    put(M.LIMITERS["thermal"], np.clip(tctl, 0, 100))
    put(M.LIMITERS["stapm"], 15.0 + 25.0 * c)
    for key in ("ppt_fast", "ppt_slow", "tdc", "edc"):
        put(M.LIMITERS[key], np.clip(100.0 * cpu_w / 120.0, 0, 100) * (0.6 if key in ("tdc", "edc") else 1.0))
    put(M.CPU_CLOCK, 1500.0 + 3000.0 * c)
    put(M.CPU_FREQ_LIMIT, np.full(n, 5100.0))
    put(M.CPU_USAGE, 10.0 + 70.0 * c)
    put(M.GPU_POWER, gpu_w)
    put(M.GPU_CLOCK, 300.0 + 1700.0 * np.clip(load / 100.0, 0, 1))
    put(M.GPU_TEMP, temp)
    put(M.GPU_HOTSPOT, temp + 11.0)
    put(M.GPU_MEMJ, temp + 8.0)
    put(M.GPU_LOAD, load)
    for name in (M.GPU_PERF_THERMAL, M.GPU_PERF_POWER):
        put(name, np.zeros(n))
    extras = np.column_stack([load, fps, frame_ms, busy])
    extras = extras[:, [i for i, (c, _) in enumerate(GAME_EXTRA) if c not in ix]]
    return np.hstack([rows, extras])


def make_game_trace(base_csv: str | Path, variant: str = "normal", seed: int = 0) -> pd.DataFrame:
    """Synthetic game session as a DataFrame (one row per 2 s, unique column names, no t_s).

    ``normal``: idle 20 s, launch/menu plateau 60 s (GPU ~60 W, load 70%, 140 FPS), loading dip 5 s,
    benchmark 120 s (GPU ~110 W, CPU +15 W, 80 FPS), menu 30 s, idle 80 s.  ``heavy``: the menu draws
    more than the benchmark (only the FPS drop reveals it).  ``double``: two benchmark runs.
    Ground truth: ``game_truth(variant)`` (also in ``df.attrs["truth"]``). Other columns are blended
    between the idle and the loaded rows of ``base_csv`` according to CPU power.
    """
    cols, _sensors, data = load_log(base_csv)
    return _trace_frame(cols, data, variant, seed)


def _trace_frame(cols: list[str], data: np.ndarray, variant: str, seed: int) -> pd.DataFrame:
    mat = _game_matrix(cols, data, variant, seed)
    extra = [c for c, _ in GAME_EXTRA if c not in cols]
    df = pd.DataFrame(mat, columns=unique_columns(list(cols) + extra))
    df.attrs["truth"] = game_truth(variant)
    return df


class SharedMemorySimulator:
    def __init__(self, csv_path: str | Path, mapping_name: str = DEFAULT_SIM_MAPPING, speed: float = 1.0,
                 game: str | None = None) -> None:
        """``game`` ("normal" | "heavy" | "double") adds GPU load / PresentMon columns to the mapping and
        enables ``set_mode("game")``, which replays a synthetic game trace (held at its last row)."""
        self.columns, self.sensor_per_col, self.data = load_log(csv_path)
        self.base_data = self.data
        self.game_data: np.ndarray | None = None
        self._mode = "base"
        self._i = 0
        self._lock = threading.RLock()
        if game:
            base_cols = list(self.columns)
            trace = _trace_frame(base_cols, self.base_data, game, seed=0)
            extra = [(c, sn) for c, sn in GAME_EXTRA if c not in base_cols]
            self.game_data = trace.to_numpy(dtype=float)
            # base mode: GPU load derived from GPU power, FPS columns empty
            ext = np.full((len(self.base_data), len(extra)), np.nan)
            if M.GPU_POWER in base_cols and extra and extra[0][0] == M.GPU_LOAD:
                gp = np.nan_to_num(self.base_data[:, base_cols.index(M.GPU_POWER)])
                ext[:, 0] = np.clip(100.0 * gp / 140.0, 0, 100)
            self.data = self.base_data = np.hstack([self.base_data, ext])
            self.columns = base_cols + [c for c, _ in extra]
            self.sensor_per_col = list(self.sensor_per_col) + [sn for _, sn in extra]
        self.mapping_name = mapping_name
        self.speed = speed
        self.loop = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._handle: int | None = None
        self._view: int | None = None
        self._buf: ctypes.Array | None = None
        self._off_r = 0
        self._create_mapping()

    def _create_mapping(self) -> None:
        sensors = list(dict.fromkeys(self.sensor_per_col))
        index = {n: i for i, n in enumerate(sensors)}
        n_s, n_r = len(sensors), len(self.columns)
        off_s = HEADER_FMT.size
        off_r = off_s + n_s * SENSOR_FMT.size
        size = off_r + n_r * READING_FMT.size
        self._handle = _k32.CreateFileMappingW(
            INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, size, self.mapping_name
        )
        if not self._handle:
            raise OSError(f"CreateFileMappingW failed (error {ctypes.get_last_error()})")
        self._view = _k32.MapViewOfFile(self._handle, FILE_MAP_ALL_ACCESS, 0, 0, size)
        if not self._view:
            raise OSError(f"MapViewOfFile failed (error {ctypes.get_last_error()})")
        self._buf = (ctypes.c_char * size).from_address(self._view)
        self._off_r = off_r
        for i, name in enumerate(sensors):
            SENSOR_FMT.pack_into(self._buf, off_s + i * SENSOR_FMT.size, 0x10000 + i, i,
                                 _enc(name, 128), _enc(name, 128))
        for j, col in enumerate(self.columns):
            label, unit = split_column(col)
            READING_FMT.pack_into(
                self._buf, off_r + j * READING_FMT.size,
                _UNIT_TYPES.get(unit, 8), index[self.sensor_per_col[j]], j,
                _enc(label, 128), _enc(label, 128), _enc(unit, 16), 0.0, 0.0, 0.0, 0.0,
            )
        HEADER_FMT.pack_into(
            self._buf, 0, SIG_VALID, 2, 0, int(time.time()),
            off_s, SENSOR_FMT.size, n_s, off_r, READING_FMT.size, n_r,
        )

    def set_mode(self, mode: str) -> None:
        """"base" replays the sample log (looping); "game" replays the synthetic game trace from its start."""
        if mode == "game" and self.game_data is None:
            raise ValueError("simulator was created without game=...")
        with self._lock:
            self._mode = mode
            self.data = self.game_data if mode == "game" else self.base_data
            self.write_row(0)
            self._i = 1

    def write_row(self, i: int) -> None:
        """Write data row i (wrapping in base mode, holding the last row in game mode)."""
        assert self._buf is not None
        row = self.data[min(i, len(self.data) - 1) if self._mode == "game" else i % len(self.data)]
        base = self._off_r + _DOUBLES_OFFSET
        for j, v in enumerate(row):
            struct.pack_into("<4d", self._buf, base + j * READING_FMT.size, v, v, v, v)
        struct.pack_into("<q", self._buf, 12, int(time.time()))

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                self.write_row(self._i)
                self._i += 1
                if self._i >= len(self.data) and not self.loop and self._mode == "base":
                    break
            self._stop.wait(2.0 / self.speed)

    def start(self, loop: bool = False) -> None:
        self.loop = loop
        self.write_row(0)
        self._i = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="hwinfo-sim")
        self._thread.start()

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    def close(self) -> None:
        self.stop()
        self._buf = None
        if self._view:
            _k32.UnmapViewOfFile(self._view)
            self._view = None
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> "SharedMemorySimulator":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a HWiNFO CSV into shared memory")
    ap.add_argument("csv")
    ap.add_argument("--mapping", default=DEFAULT_SIM_MAPPING)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    with SharedMemorySimulator(args.csv, args.mapping, args.speed) as sim:
        print(f"Simulating {len(sim.data)} rows x {len(sim.columns)} sensors on {args.mapping}")
        sim.start(loop=args.loop)
        try:
            while sim.is_running():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
