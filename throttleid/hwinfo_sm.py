"""Reader for the HWiNFO shared-memory sensor interface."""
from __future__ import annotations

import ctypes
import re
import struct
from ctypes import wintypes
from typing import NamedTuple

DEFAULT_MAPPING = r"Global\HWiNFO_SENS_SM2"
SIG_VALID = 0x53695748  # 'HWiS'
SIG_DEAD = 0x44414544  # 'DEAD'
FILE_MAP_READ = 4

HEADER_FMT = struct.Struct("<3Iq6I")
SENSOR_FMT = struct.Struct("<II128s128s")
READING_FMT = struct.Struct("<III128s128s16s4d")


class HWiNFONotAvailable(Exception):
    """HWiNFO shared memory is missing, stopped, or unreadable."""


class Snapshot(NamedTuple):
    poll_time: float
    columns: list[str]
    values: list[float]
    sensor_names: list[str]
    units: list[str]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenFileMappingW.restype = wintypes.HANDLE
_k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
_k32.MapViewOfFile.restype = ctypes.c_void_p
_k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
_k32.UnmapViewOfFile.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL


def _cstr(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("cp1252", errors="replace")


def column_name(label: str, unit: str) -> str:
    return f"{label} [{unit}]" if unit else label


def unique_columns(columns: list[str]) -> list[str]:
    """pandas-style dedup: 'x', 'x.1', 'x.2'."""
    seen: dict[str, int] = {}
    used = set(columns)
    out: list[str] = []
    for col in columns:
        if col not in seen:
            seen[col] = 0
            out.append(col)
            continue
        n = seen[col]
        while True:
            n += 1
            cand = f"{col}.{n}"
            if cand not in used:
                break
        seen[col] = n
        used.add(cand)
        out.append(cand)
    return out


def _check_signature(sig: int) -> None:
    if sig == SIG_DEAD:
        raise HWiNFONotAvailable("HWiNFO stopped")
    if sig != SIG_VALID:
        raise HWiNFONotAvailable(f"bad signature 0x{sig:08X}")


def parse_snapshot(buf: bytes) -> Snapshot:
    """Parse a full copy of the shared-memory region."""
    sig, _ver, _rev, poll, off_s, size_s, num_s, off_r, size_r, num_r = HEADER_FMT.unpack_from(buf, 0)
    _check_signature(sig)
    sensors = [_cstr(SENSOR_FMT.unpack_from(buf, off_s + i * size_s)[3]) for i in range(num_s)]
    columns: list[str] = []
    values: list[float] = []
    names: list[str] = []
    units: list[str] = []
    for i in range(num_r):
        f = READING_FMT.unpack_from(buf, off_r + i * size_r)
        unit = _cstr(f[5])
        columns.append(column_name(_cstr(f[4]), unit))
        values.append(f[6])
        units.append(unit)
        names.append(sensors[f[1]] if f[1] < len(sensors) else "")
    return Snapshot(float(poll), columns, values, names, units)


# HWiNFO adds these group averages to its own CSV logs, but not to shared memory.
# Recreate them (plain mean of members; matches HWiNFO's CSV values to rounding) so live
# CSVs and metrics use the same column names as logged files.
GROUP_AVERAGES: list[tuple[str, str, str]] = [
    ("Core VIDs (avg)", "V", r"^Core \d+ VID \[V\]$"),
    ("Core Clocks (avg)", "MHz", r"^Core \d+ Clock( \(perf #[^)]*\))? \[MHz\]$"),
    ("Core Effective Clocks (avg)", "MHz", r"^Core \d+ T\d+ Effective Clock \[MHz\]$"),
    ("Core Temperatures (avg)", "°C", r"^Core\d+ \(CCD\d+\) \[°C\]$"),
    ("L3 Temperatures (avg)", "°C", r"^L3 Cache \(CCD\d+\) \[°C\]$"),
    ("Core Powers (avg)", "W", r"^Core \d+ Power \[W\]$"),
]


# Prefer HWiNFO's own aggregate when shared memory has it. Live, the per-thread effective clocks
# do not average to HWiNFO's CSV value (T1 threads read near 0 under load), but
# 'Average Effective Clock' matches the CSV '(avg)' column.
GROUP_SOURCES: dict[str, str] = {
    "Core Effective Clocks (avg) [MHz]": "Average Effective Clock [MHz]",
}


GPU_SENSOR_RE = re.compile(r"^GPU \[#\d+\]")
DGPU_MARKER = "GPU Power [W]"


def drop_secondary_gpus(snap: Snapshot) -> Snapshot:
    """Keep only the discrete GPU's readings when HWiNFO reports several GPUs.

    Integrated and discrete GPUs share reading names ('GPU Temperature', 'GPU Clock', ...), and
    HWiNFO may list the iGPU first (e.g. Radeon 610M before an RTX 4070), so the first match would
    silently be the iGPU. The dGPU is the GPU sensor that reports 'GPU Power [W]'."""
    gpu_sensors = {n for n in snap.sensor_names if GPU_SENSOR_RE.match(n)}
    if len(gpu_sensors) < 2:
        return snap
    keep = {n for c, n in zip(snap.columns, snap.sensor_names) if n in gpu_sensors and c == DGPU_MARKER}
    if not keep:
        return snap
    idx = [i for i, n in enumerate(snap.sensor_names) if n not in gpu_sensors or n in keep]
    return Snapshot(snap.poll_time, [snap.columns[i] for i in idx], [snap.values[i] for i in idx],
                    [snap.sensor_names[i] for i in idx], [snap.units[i] for i in idx])


def normalize_snapshot(snap: Snapshot) -> Snapshot:
    """Make live snapshots look like HWiNFO CSV logs: one GPU, plus the '(avg)' group columns."""
    return add_group_averages(drop_secondary_gpus(snap))


def add_group_averages(snap: Snapshot) -> Snapshot:
    """Append HWiNFO's CSV-only '(avg)' columns when they are missing from a snapshot."""
    columns, values = list(snap.columns), list(snap.values)
    names, units = list(snap.sensor_names), list(snap.units)
    present = set(columns)
    for label, unit, pattern in GROUP_AVERAGES:
        col = column_name(label, unit)
        if col in present:
            continue
        src = GROUP_SOURCES.get(col)
        if src in present:
            i = snap.columns.index(src)
            idx, value = [i], snap.values[i]
        else:
            rx = re.compile(pattern)
            idx = [i for i, c in enumerate(snap.columns) if rx.match(c)]
            if not idx:
                continue
            value = sum(snap.values[i] for i in idx) / len(idx)
        columns.append(col)
        values.append(value)
        names.append(snap.sensor_names[idx[0]])
        units.append(unit)
    return Snapshot(snap.poll_time, columns, values, names, units)


def add_rtss(snap: Snapshot, reading) -> Snapshot:
    """Append the RTSS frame-rate columns (NaN when RTSS has no active game), so the column set stays
    the same whether or not RTSS is running. ``reading`` is an ``rtss.RtssReading`` or None."""
    from . import rtss
    nan = float("nan")
    vals = [reading.fps, reading.frame_time_ms] if reading is not None else [nan, nan]
    return Snapshot(snap.poll_time, snap.columns + list(rtss.COLUMNS), snap.values + vals,
                    snap.sensor_names + [rtss.SENSOR] * len(rtss.COLUMNS), snap.units + list(rtss.UNITS))


class HWiNFOReader:
    def __init__(self, mapping_name: str = DEFAULT_MAPPING, rtss: bool = False) -> None:
        """``rtss=True`` adds RivaTuner's frame rate (preferred FPS source; real hardware only)."""
        self.mapping_name = mapping_name
        self._handle: int | None = None
        self._rtss = None
        if rtss:
            from .rtss import RTSSReader
            self._rtss = RTSSReader()

    def open(self) -> None:
        if self._handle:
            return
        handle = _k32.OpenFileMappingW(FILE_MAP_READ, False, self.mapping_name)
        if not handle:
            raise HWiNFONotAvailable(
                f"cannot open {self.mapping_name} (error {ctypes.get_last_error()}); "
                "is HWiNFO running with Shared Memory Support enabled?"
            )
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None
        if self._rtss is not None:
            self._rtss.close()

    def __enter__(self) -> "HWiNFOReader":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _copy(self, length: int) -> bytes:
        view = _k32.MapViewOfFile(self._handle, FILE_MAP_READ, 0, 0, length)
        if not view:
            raise HWiNFONotAvailable(f"MapViewOfFile failed (error {ctypes.get_last_error()})")
        try:
            return ctypes.string_at(view, length)
        finally:
            _k32.UnmapViewOfFile(view)

    def read(self) -> Snapshot:
        """Read one consistent snapshot (header first, then the full region in one copy)."""
        if not self._handle:
            self.open()
        sig, _v, _r, _p, off_s, size_s, num_s, off_r, size_r, num_r = HEADER_FMT.unpack(
            self._copy(HEADER_FMT.size)
        )
        _check_signature(sig)
        total = max(off_s + size_s * num_s, off_r + size_r * num_r)
        snap = normalize_snapshot(parse_snapshot(self._copy(total)))
        return add_rtss(snap, self._rtss.read()) if self._rtss is not None else snap
