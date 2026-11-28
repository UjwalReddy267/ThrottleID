"""Frame rate from RivaTuner Statistics Server (RTSS) shared memory.

RTSS hooks every 3D application and publishes per-application frame counters in the
``RTSSSharedMemoryV2`` mapping (layout: RTSSSharedMemory.h from the RTSS SDK):

    header: DWORD signature 'RTSS', version, appEntrySize, appArrOffset, appArrSize, ...
    app entry: DWORD processId; char name[260]; DWORD flags, time0, time1, frames, frameTime(us), ...

The framerate RTSS shows is ``1000 * frames / (time1 - time0)`` (times are GetTickCount
milliseconds of its averaging window); ``frameTime`` is the last frame's time in microseconds.

Several applications can be hooked at once (the game, a browser, overlays). Known non-game
processes are ignored; of the rest, the entry that owns the foreground window wins, else the most
recently updated active one. Reading never raises: no RTSS -> ``None``.
"""
from __future__ import annotations

import ctypes
import os
import struct
from ctypes import wintypes
from typing import NamedTuple

MAPPING = "RTSSSharedMemoryV2"
SIGNATURE = 0x52545353  # 'RTSS'
FILE_MAP_READ = 4
HEADER_FMT = struct.Struct("<4sIIII")  # signature, version, appEntrySize, appArrOffset, appArrSize
APP_FMT = struct.Struct("<I260sIIIII")  # pid, name, flags, time0, time1, frames, frameTime_us
ACTIVE_MS = 3000  # an entry whose window ended longer ago than this is not rendering now
MAX_ENTRIES = 1024

# hooked processes that are never the game being benchmarked
NON_GAMES = {
    "chrome.exe", "msedge.exe", "firefox.exe", "opera.exe", "brave.exe", "msedgewebview2.exe",
    "explorer.exe", "dwm.exe", "claude.exe", "code.exe", "discord.exe", "steamwebhelper.exe",
    "epicgameslauncher.exe", "galaxyclient.exe", "nvidia overlay.exe", "nvidia app.exe",
    "rtss.exe", "msiafterburner.exe", "hwinfo64.exe", "furmark.exe", "cinebench.exe",
    "python.exe", "pythonw.exe", "gameoverlayui64.exe", "gameoverlayui.exe", "obs64.exe", "teams.exe", "ms-teams.exe", "slack.exe",
}

COL_FPS = "RTSS Framerate [FPS]"
COL_FRAME_TIME = "RTSS Frame Time [ms]"
COLUMNS = (COL_FPS, COL_FRAME_TIME)
UNITS = ("FPS", "ms")
SENSOR = "RTSS"


class RtssReading(NamedTuple):
    fps: float
    frame_time_ms: float
    process: str
    pid: int


class AppEntry(NamedTuple):
    pid: int
    name: str
    time0: int
    time1: int
    frames: int
    frame_time_us: int


def parse_entries(buf: bytes) -> list[AppEntry]:
    """All non-empty application entries of a full copy of the mapping."""
    if len(buf) < HEADER_FMT.size:
        return []
    sig, version, entry_size, arr_offset, arr_size = HEADER_FMT.unpack_from(buf, 0)
    if int.from_bytes(sig, "little") != SIGNATURE or version < 0x00020000 or entry_size < APP_FMT.size:
        return []
    out: list[AppEntry] = []
    for i in range(min(arr_size, MAX_ENTRIES)):
        off = arr_offset + i * entry_size
        if off + APP_FMT.size > len(buf):
            break
        pid, raw, _flags, t0, t1, frames, ft = APP_FMT.unpack_from(buf, off)
        if not pid:
            continue
        name = os.path.basename(raw.split(b"\0", 1)[0].decode("cp1252", errors="replace"))
        out.append(AppEntry(pid, name, t0, t1, frames, ft))
    return out


def pick(entries: list[AppEntry], now_ms: int, foreground_pid: int | None) -> RtssReading | None:
    """The game's current frame rate: foreground entry first, else the freshest non-game-excluded one."""
    def active(e: AppEntry) -> bool:
        age = (now_ms - e.time1) & 0xFFFFFFFF  # GetTickCount wraps after ~49 days
        return e.frames > 0 and e.time1 > e.time0 and age <= ACTIVE_MS

    games = [e for e in entries if active(e) and e.name.lower() not in NON_GAMES]
    chosen = next((e for e in games if foreground_pid and e.pid == foreground_pid), None)
    if chosen is None:  # e.g. the user switched to the dashboard mid-benchmark
        chosen = max(games, key=lambda e: e.time1, default=None)
    if chosen is None:
        return None
    fps = 1000.0 * chosen.frames / (chosen.time1 - chosen.time0)
    ft = chosen.frame_time_us / 1000.0 if chosen.frame_time_us else (1000.0 / fps if fps > 0 else float("nan"))
    return RtssReading(fps, ft, chosen.name, chosen.pid)


# ---- Windows access -----------------------------------------------------------------------------
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenFileMappingW.restype = wintypes.HANDLE
_k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
_k32.MapViewOfFile.restype = ctypes.c_void_p
_k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.GetTickCount.restype = wintypes.DWORD
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_u32.GetForegroundWindow.restype = wintypes.HWND
_u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]


def foreground_pid() -> int | None:
    hwnd = _u32.GetForegroundWindow()
    if not hwnd:
        return None
    pid = wintypes.DWORD(0)
    _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value) or None


class RTSSReader:
    """Reads the game's frame rate from RTSS; ``read()`` returns None whenever RTSS has nothing."""

    def __init__(self, mapping: str = MAPPING) -> None:
        self.mapping = mapping
        self._handle: int | None = None

    def _open(self) -> bool:
        if not self._handle:
            self._handle = _k32.OpenFileMappingW(FILE_MAP_READ, False, self.mapping) or None
        return bool(self._handle)

    def close(self) -> None:
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None

    def _copy(self) -> bytes:
        view = _k32.MapViewOfFile(self._handle, FILE_MAP_READ, 0, 0, 0)  # whole mapping
        if not view:
            raise OSError(ctypes.get_last_error(), "MapViewOfFile failed")
        try:
            head = ctypes.string_at(view, HEADER_FMT.size)
            _sig, _v, entry_size, arr_offset, arr_size = HEADER_FMT.unpack(head)
            total = arr_offset + min(arr_size, MAX_ENTRIES) * entry_size
            return ctypes.string_at(view, max(total, HEADER_FMT.size))
        finally:
            _k32.UnmapViewOfFile(view)

    def read(self) -> RtssReading | None:
        try:
            if not self._open():
                return None
            return pick(parse_entries(self._copy()), int(_k32.GetTickCount()), foreground_pid())
        except Exception:
            self.close()  # RTSS restarted / mapping vanished: reopen next time
            return None
