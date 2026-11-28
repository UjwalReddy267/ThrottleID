"""Stress-load launchers (Cinebench, Prime95, FurMark, dummy) with process-tree control."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

STOP_WAIT_S = 5.0

CB_SCORE_RE = re.compile(r"CB\s+([\d.]+)")
PRIME_ERROR_RE = re.compile(
    r"FATAL ERROR|ROUNDING|hardware failure|Possible hardware errors", re.IGNORECASE
)
PRIME_BACKUP_SUFFIX = ".throttleid.bak"


class LoadError(RuntimeError):
    """Raised when a load cannot be started."""


# ------------------------------------------------------------------ helpers

def kill_process_tree(root: psutil.Process | None, extra: list[psutil.Process] | None = None) -> None:
    """Terminate ``root`` and all descendants (children first), kill after STOP_WAIT_S. Never raises."""
    procs: list[psutil.Process] = list(extra or [])
    if root is not None:
        try:
            procs.extend(root.children(recursive=True))
        except psutil.Error:
            pass
        procs.append(root)
    # De-duplicate; children were collected before the parent so they come first.
    uniq: dict[int, psutil.Process] = {}
    for p in procs:
        uniq.setdefault(p.pid, p)
    ordered = list(uniq.values())
    for p in ordered:
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(ordered, timeout=STOP_WAIT_S)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=STOP_WAIT_S)


def parse_cinebench_score(text: str) -> float | None:
    """Last ``CB <score>`` occurrence in Cinebench stdout, or None."""
    matches = CB_SCORE_RE.findall(text)
    for raw in reversed(matches):
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def update_prime_txt(
    path: Path,
    min_fft_k: int,
    max_fft_k: int,
    avx512: bool,
    threads: int = 0,
    torture_time_min: int = 6,
) -> None:
    """Rewrite Prime95's prime.txt keys for a Small-FFT in-place torture test.

    Other lines are preserved; the original is backed up once (prime.txt.throttleid.bak).
    """
    backup = path.with_name(path.name + PRIME_BACKUP_SUFFIX)
    lines: list[str] = []
    if path.exists():
        if not backup.exists():
            shutil.copy2(path, backup)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    set_keys: dict[str, str] = {
        "StressTester": "1",
        "UsePrimenet": "0",
        "MinTortureFFT": str(int(min_fft_k)),
        "MaxTortureFFT": str(int(max_fft_k)),
        "TortureMem": "0",
        "TortureTime": str(int(torture_time_min)),
    }
    # Prime95 30.x keys (checked against 30.19's binary): TortureCores + TortureHyperthreading.
    set_keys["TortureHyperthreading"] = "1"
    if threads > 0:
        set_keys["TortureCores"] = str(int(threads))
    remove_keys: set[str] = {"torturethreads"}
    if threads <= 0:
        remove_keys.add("torturecores")
    if avx512:
        remove_keys.add("cpusupportsavx512f")
    else:
        set_keys["CpuSupportsAVX512F"] = "0"

    wanted = {k.lower(): k for k in set_keys}
    done: set[str] = set()
    out: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip().lower() if "=" in line else ""
        if key in remove_keys:
            continue
        if key in wanted:
            if key in done:
                continue  # drop duplicate definitions
            out.append(f"{wanted[key]}={set_keys[wanted[key]]}")
            done.add(key)
        else:
            out.append(line)
    for lk, k in wanted.items():
        if lk not in done:
            out.append(f"{k}={set_keys[k]}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def scan_prime_results(text: str) -> list[str]:
    """Return lines of Prime95 results text that indicate hardware errors."""
    return [ln.strip() for ln in text.splitlines() if PRIME_ERROR_RE.search(ln)]


# --------------------------------------------------------------------- base

class Load:
    """Base class for a stress load that runs as an external process tree."""

    kind = "load"

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        exe: str | Path | None = None,
        duration_s: float | None = None,
        work_dir: str | Path | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.exe = str(exe) if exe else str(cfg.get("tools", {}).get(self.kind, "") or "")
        self.duration_s = duration_s
        self.work_dir = Path(work_dir) if work_dir else None
        self.log_path = Path(log_path) if log_path else None
        self.pid: int | None = None
        self.started_at: float | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._known: dict[int, psutil.Process] = {}

    # -- to be provided by subclasses
    def _command(self) -> str | list[str]:
        raise NotImplementedError

    def _cwd(self) -> str | None:
        return str(Path(self.exe).parent) if self.exe else None

    def _prepare(self) -> None:
        """Hook run after exe validation, before launch."""

    def _requires_exe(self) -> bool:
        return True

    def result(self) -> dict[str, Any]:
        return {}

    # -- common behaviour
    def _validate(self) -> None:
        if not self._requires_exe():
            return
        if not self.exe:
            raise LoadError(f"{self.kind}: no executable path configured")
        if not Path(self.exe).is_file():
            raise LoadError(f"{self.kind}: executable not found: {self.exe}")

    def start(self) -> None:
        if self._proc is not None:
            raise LoadError(f"{self.kind}: already started")
        self._validate()
        self._prepare()
        stdout: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_path, "wb")
            stdout = self._log_fh
        try:
            self._proc = subprocess.Popen(
                self._command(),
                cwd=self._cwd(),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=subprocess.STDOUT if self._log_fh else subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        except OSError as exc:
            self._close_log()
            raise LoadError(f"{self.kind}: failed to launch: {exc}") from exc
        self.pid = self._proc.pid
        self.started_at = time.time()
        self._refresh_known()

    def _refresh_known(self) -> None:
        if self.pid is None:
            return
        try:
            root = psutil.Process(self.pid)
            for p in [root, *root.children(recursive=True)]:
                self._known[p.pid] = p
        except psutil.Error:
            pass

    def _live_known(self) -> list[psutil.Process]:
        live = []
        for p in self._known.values():
            try:
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    live.append(p)
            except psutil.Error:
                continue
        return live

    def is_running(self) -> bool:
        """True while the launched process or any tracked descendant is alive."""
        if self._proc is None:
            return False
        if self._proc.poll() is None:
            self._refresh_known()
            return True
        # Wrapper exited (e.g. cmd.exe); the real tool may still be running.
        return bool(self._live_known())

    def stop(self) -> None:
        """Terminate the whole process tree. Idempotent; never raises."""
        try:
            if self._proc is not None:
                self._refresh_known()
                root = self._known.get(self.pid) if self.pid else None
                others = [p for p in self._known.values() if p is not root]
                kill_process_tree(root, others)
                try:
                    self._proc.wait(timeout=STOP_WAIT_S)
                except (subprocess.TimeoutExpired, OSError):
                    pass
        finally:
            self._close_log()

    def _close_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def read_log(self) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        return self.log_path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- Cinebench

class _COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]


class _SMALL_RECT(ctypes.Structure):
    _fields_ = [("L", ctypes.c_short), ("T", ctypes.c_short), ("R", ctypes.c_short), ("B", ctypes.c_short)]


class _CSBI(ctypes.Structure):
    _fields_ = [("size", _COORD), ("cursor", _COORD), ("attr", ctypes.c_ushort),
                ("window", _SMALL_RECT), ("maxsize", _COORD)]


def read_console_text(pid: int) -> str | None:
    """Read the visible text of the console owned by process ``pid`` (None if unavailable).

    Detaches this process from its own console while reading; std handles redirected to
    files or pipes keep working."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.FreeConsole()
    if not k32.AttachConsole(pid):
        return None
    try:
        h = k32.CreateFileW("CONOUT$", 0xC0000000, 3, None, 3, 0, None)
        if not h or h == ctypes.c_void_p(-1).value:
            return None
        try:
            info = _CSBI()
            if not k32.GetConsoleScreenBufferInfo(ctypes.c_void_p(h), ctypes.byref(info)):
                return None
            width = info.size.X
            n = width * (info.cursor.Y + 1)
            buf = ctypes.create_unicode_buffer(n)
            got = ctypes.c_ulong()
            k32.ReadConsoleOutputCharacterW(ctypes.c_void_p(h), buf, n, _COORD(0, 0), ctypes.byref(got))
            text = buf.value[: got.value]
            return "\n".join(text[i:i + width].rstrip() for i in range(0, len(text), width))
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))
    finally:
        k32.FreeConsole()


class CinebenchLoad(Load):
    """Cinebench (R23/2024). With ``parentconsole`` it writes results (``CB <score>``) to the
    parent's *console*, not to redirected stdout, so it runs under a hidden console owned by
    cmd.exe whose screen buffer we read. cmd lingers ~5 s after Cinebench exits so the final
    score line can be captured."""

    kind = "cinebench"
    CAPTURE_EVERY_S = 2.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._console = ""
        self._last_capture = 0.0

    def _duration(self) -> int:
        d = self.duration_s if self.duration_s is not None else self.cfg["durations"]["cinebench_s"]
        return int(d)

    def _command(self) -> str:
        extra = " ".join(str(a) for a in self.cfg.get("args", {}).get("cinebench", []))
        cmd = (
            f'cmd /c start /b /wait "parentconsole" "{self.exe}" '
            f"g_CinebenchCpuXTest=true g_CinebenchMinimumTestDuration={self._duration()} {extra}"
        ).rstrip()
        return f"{cmd} & ping -n 6 127.0.0.1 >nul"

    def start(self) -> None:
        if self._proc is not None:
            raise LoadError(f"{self.kind}: already started")
        self._validate()
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE: the console only carries Cinebench's text output
        try:
            self._proc = subprocess.Popen(self._command(), cwd=self._cwd(), startupinfo=si,
                                          creationflags=subprocess.CREATE_NEW_CONSOLE)
        except OSError as exc:
            raise LoadError(f"{self.kind}: failed to launch: {exc}") from exc
        self.pid = self._proc.pid
        self.started_at = time.time()
        self._refresh_known()

    def _capture(self, force: bool = False) -> None:
        now = time.time()
        if self.pid is None or (not force and now - self._last_capture < self.CAPTURE_EVERY_S):
            return
        self._last_capture = now
        text = read_console_text(self.pid)
        if text and text != self._console:
            self._console = text
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self.log_path.write_text(text, encoding="utf-8")

    def is_running(self) -> bool:
        running = super().is_running()
        if self._proc is not None and self._proc.poll() is None:
            self._capture()
        return running

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._capture(force=True)
        super().stop()

    def read_log(self) -> str:
        return self._console or super().read_log()

    def result(self) -> dict[str, Any]:
        return {"score": parse_cinebench_score(self.read_log()), "log": str(self.log_path or "")}


# ------------------------------------------------------------------ Prime95

class Prime95Load(Load):
    kind = "prime95"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._results_offset = 0

    @property
    def _results_path(self) -> Path:
        return Path(self.exe).parent / "results.txt"

    def _prepare(self) -> None:
        p95 = self.cfg["prime95"]
        update_prime_txt(
            Path(self.exe).parent / "prime.txt",
            min_fft_k=p95["min_fft_k"],
            max_fft_k=p95["max_fft_k"],
            avx512=bool(p95["avx512"]),
            threads=int(p95.get("threads", 0)),
            torture_time_min=int(p95.get("torture_time_min", 6)),
        )
        rp = self._results_path
        self._results_offset = rp.stat().st_size if rp.exists() else 0

    def _command(self) -> list[str]:
        return [self.exe, "-t", *map(str, self.cfg.get("args", {}).get("prime95", []))]

    def appended_results(self) -> str:
        rp = self._results_path
        if not rp.exists():
            return ""
        with open(rp, "rb") as fh:
            fh.seek(self._results_offset)
            return fh.read().decode("utf-8", errors="replace")

    def result(self) -> dict[str, Any]:
        return {"errors": scan_prime_results(self.appended_results())}


# ------------------------------------------------------------------ FurMark

class FurMarkLoad(Load):
    kind = "furmark"

    def _command(self) -> list[str]:
        fm = self.cfg["furmark"]
        d = self.duration_s if self.duration_s is not None else self.cfg["durations"]["furmark_max_s"]
        cmd = [
            self.exe,
            "--demo", str(fm["demo"]),
            "--width", str(fm["width"]),
            "--height", str(fm["height"]),
            "--max-time", str(int(d)),
        ]
        return cmd + [str(a) for a in self.cfg.get("args", {}).get("furmark", [])]


# -------------------------------------------------------------------- Dummy

class DummyLoad(Load):
    kind = "dummy"

    def __init__(self, cfg: dict[str, Any] | None = None, *, code: str | None = None, **kwargs: Any) -> None:
        super().__init__(cfg or {}, **kwargs)
        self.code = code

    def _requires_exe(self) -> bool:
        return False

    def _cwd(self) -> str | None:
        return str(self.work_dir) if self.work_dir else None

    def _command(self) -> list[str]:
        secs = self.duration_s if self.duration_s is not None else 5
        code = self.code or f"import time; time.sleep({float(secs)})"
        return [sys.executable, "-c", code]

    def result(self) -> dict[str, Any]:
        return {"exit_code": self._proc.poll() if self._proc else None}


# ------------------------------------------------------------------ factory

_KINDS: dict[str, type[Load]] = {
    "cinebench": CinebenchLoad,
    "prime95": Prime95Load,
    "furmark": FurMarkLoad,
    "dummy": DummyLoad,
}


def make_load(kind: str, cfg: dict[str, Any], **overrides: Any) -> Load:
    """Create a load by kind. Overrides: exe, duration_s, work_dir, log_path (dummy: code)."""
    try:
        cls = _KINDS[kind]
    except KeyError:
        raise LoadError(f"unknown load kind: {kind!r}") from None
    return cls(cfg, **overrides)
