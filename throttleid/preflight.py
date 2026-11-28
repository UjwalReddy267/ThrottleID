"""Pre-flight checks run before a test suite starts."""
from __future__ import annotations

import fnmatch
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import psutil

CPU_TESTS = {"idle", "cinebench", "prime95", "game"}  # "game" = optional game benchmarks (need both)
GPU_TESTS = {"furmark", "game"}
TOOL_TESTS = ("cinebench", "prime95", "furmark")

CPU_REQUIRED = [
    "CPU Package Power [W]",
    "Core Effective Clocks (avg) [MHz]",
    "CPU (Tctl/Tdie) [°C]",
    "Thermal Limit [%]",
]
CPU_OPTIONAL = [
    "APU STAPM Limit [%]",
    "CPU PPT FAST Limit [%]",
    "CPU PPT SLOW Limit [%]",
    "CPU TDC Limit [%]",
    "CPU EDC Limit [%]",
    "Frequency Limit - Global [MHz]",
    "CPU VDDCR_VDD VRM (SVI3 TFN) [°C]",
    "CPU Fan [RPM]",
]
GPU_REQUIRED = ["GPU Power [W]", "GPU Temperature [°C]", "GPU Clock [MHz]"]
GPU_OPTIONAL = [
    "GPU Hot Spot Temperature [°C]",
    "GPU Memory Junction Temperature [°C]",
    "Performance Limit - *",
    "GPU Fan [RPM]",
]

POLL_GAP_S = 2.5
CPU_SAMPLE_S = 3.0
CPU_BUSY_PCT = 5.0


@dataclass
class Check:
    name: str
    status: str  # 'ok' | 'warn' | 'fail'
    detail: str = ""


def _present(columns: Iterable[str], pattern: str) -> bool:
    cols = list(columns)
    if "*" in pattern:
        return any(fnmatch.fnmatchcase(c, pattern) for c in cols)
    return pattern in cols


def _column_check(label: str, columns: list[str], required: list[str], optional: list[str]) -> Check:
    missing_req = [c for c in required if not _present(columns, c)]
    if missing_req:
        return Check(f"{label} columns", "fail", "missing required: " + ", ".join(missing_req))
    missing_opt = [c for c in optional if not _present(columns, c)]
    if missing_opt:
        return Check(f"{label} columns", "warn", "missing optional: " + ", ".join(missing_opt))
    return Check(f"{label} columns", "ok", "all present")


def check_columns(columns: Iterable[str], tests: Iterable[str]) -> list[Check]:
    """Pure check of HWiNFO column names against what the selected tests need."""
    cols = list(columns)
    selected = set(tests)
    checks: list[Check] = []
    if selected & CPU_TESTS:
        checks.append(_column_check("CPU", cols, CPU_REQUIRED, CPU_OPTIONAL))
    if selected & GPU_TESTS:
        checks.append(_column_check("GPU", cols, GPU_REQUIRED, GPU_OPTIONAL))
    return checks


def get_power_plan() -> str:
    """Active Windows power plan name (``powercfg /getactivescheme``), '' if unavailable."""
    try:
        out = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    # "Power Scheme GUID: <guid>  (Balanced)"
    if "(" in out and ")" in out:
        return out[out.rindex("(") + 1 : out.rindex(")")].strip()
    return out.strip()


def check_hwinfo(reader_factory: Callable[[], Any]) -> tuple[Check, list[str]]:
    """Open the reader, read twice and require poll_time to advance. Returns (check, columns)."""
    name = "HWiNFO shared memory"
    reader = reader_factory()
    try:
        reader.open()
    except Exception as exc:  # HWiNFONotAvailable or OS errors
        return Check(name, "fail", f"not available: {exc}"), []
    try:
        first = reader.read()
        time.sleep(POLL_GAP_S)
        second = reader.read()
    except Exception as exc:
        return Check(name, "fail", f"read failed: {exc}"), []
    finally:
        try:
            reader.close()
        except Exception:
            pass
    cols = list(second.columns)
    if second.poll_time == first.poll_time:
        return Check(name, "fail", "present but not updating (HWiNFO paused or stopped?)"), cols
    return Check(name, "ok", f"{len(cols)} readings, updating"), cols


def check_ac_power() -> Check:
    try:
        bat = psutil.sensors_battery()
    except Exception:
        bat = None
    if bat is None:
        return Check("AC power", "ok", "desktop / no battery")
    if bat.power_plugged:
        return Check("AC power", "ok", f"plugged in ({bat.percent:.0f}%)")
    return Check("AC power", "fail", "running on battery; connect AC power")


def check_background_cpu() -> Check:
    pct = psutil.cpu_percent(interval=CPU_SAMPLE_S)
    text = f"{pct:.1f}% over {CPU_SAMPLE_S:.0f}s"
    if pct >= CPU_BUSY_PCT:
        return Check("Background CPU", "warn", f"{text} (want < {CPU_BUSY_PCT:.0f}%)")
    return Check("Background CPU", "ok", text)


def check_power_plan() -> Check:
    return Check("Power plan", "ok", get_power_plan() or "unknown")


def check_tool_paths(cfg: dict[str, Any], tests: Iterable[str]) -> list[Check]:
    selected = set(tests)
    checks = []
    for kind in TOOL_TESTS:
        if kind not in selected:
            continue
        path = str(cfg.get("tools", {}).get(kind, "") or "")
        if path and Path(path).is_file():
            checks.append(Check(f"{kind} path", "ok", path))
        elif path:
            checks.append(Check(f"{kind} path", "fail", f"not found: {path}"))
        else:
            checks.append(Check(f"{kind} path", "fail", "not configured"))
    return checks


TOOL_PROCESSES = {"cinebench.exe", "prime95.exe", "furmark.exe", "furmark_gui.exe"}
GPU_LIMIT_MIN_FRACTION = 0.6


def check_tools_not_running() -> Check:
    """Stress tools must not already be open (Cinebench R23 is single-instance: a new launch
    hands off to the open window and exits immediately)."""
    running = sorted({p.info["name"] for p in psutil.process_iter(["name"])
                      if (p.info["name"] or "").lower() in TOOL_PROCESSES})
    if running:
        return Check("Stress tools closed", "fail", "close first: " + ", ".join(running))
    return Check("Stress tools closed", "ok", "none running")


def check_gpu_power_limit(tests: Iterable[str]) -> Check | None:
    """Warn when the NVIDIA driver enforces a GPU power limit far below the card's maximum
    (e.g. a laptop Quiet / battery-saver mode), which would make FurMark results meaningless."""
    if not set(tests) & GPU_TESTS:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=enforced.power.limit,power.max_limit",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        enforced, maximum = (float(x) for x in out.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return Check("GPU power limit", "warn", "could not query nvidia-smi")
    detail = f"{enforced:.0f} W enforced of {maximum:.0f} W max"
    if maximum > 0 and enforced < GPU_LIMIT_MIN_FRACTION * maximum:
        return Check("GPU power limit", "warn",
                     detail + " - laptop is in a low-power mode (e.g. Quiet); switch to the mode you want to test")
    return Check("GPU power limit", "ok", detail)


RTSS_PROCESS = "rtss.exe"


def rtss_running() -> bool:
    """RivaTuner Statistics Server itself is running. (Its shared memory is not a reliable sign:
    RTSSHooksLoader64.exe and hooked processes can keep the mapping open after RTSS has exited.)"""
    return any((p.info["name"] or "").lower() == RTSS_PROCESS for p in psutil.process_iter(["name"]))


def check_rtss(tests: Iterable[str]) -> Check | None:
    """Game benchmarks read FPS from RivaTuner Statistics Server; without it, HWiNFO's PresentMon."""
    if "game" not in set(tests):
        return None
    if rtss_running():
        return Check("RTSS (game FPS)", "ok", "RivaTuner Statistics Server is running")
    return Check("RTSS (game FPS)", "warn", "RivaTuner Statistics Server is not running: start it before the game "
                 "benchmarks, otherwise FPS falls back to HWiNFO's PresentMon, which can freeze on a stale value")


def run_preflight(
    cfg: dict[str, Any], tests: list[str], reader_factory: Callable[[], Any]
) -> list[Check]:
    checks: list[Check] = []
    hw, columns = check_hwinfo(reader_factory)
    checks.append(hw)
    checks.append(check_ac_power())
    checks.append(check_background_cpu())
    checks.append(check_power_plan())
    checks.extend(check_tool_paths(cfg, tests))
    checks.append(check_tools_not_running())
    gpu = check_gpu_power_limit(tests)
    if gpu is not None:
        checks.append(gpu)
    rt = check_rtss(tests)
    if rt is not None:
        checks.append(rt)
    if columns:
        checks.extend(check_columns(columns, tests))
    return checks
