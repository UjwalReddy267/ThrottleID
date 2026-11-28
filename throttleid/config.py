"""ThrottleID configuration: defaults, JSON persistence and tool auto-detection."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_PATH = DATA_DIR / "config.json"

DEFAULTS: dict[str, Any] = {
    "tools": {
        "cinebench": "",
        "prime95": "",
        "furmark": "",
    },
    "args": {
        # Extra arguments appended after the built-in ones (see loads.py).
        "cinebench": [],
        "furmark": [],
    },
    "prime95": {
        # Small FFT range -- verify for the installed Prime95 version.
        "min_fft_k": 36,
        "max_fft_k": 248,
        "avx512": True,
        "threads": 0,  # 0 = all cores (TortureCores removed); >0 sets TortureCores
        "torture_time_min": 6,  # minutes per FFT size
    },
    "furmark": {
        "demo": "furmark-gl",
        "width": 1280,
        "height": 720,
    },
    "durations": {
        "idle_min_s": 120,
        "idle_max_s": 600,
        "cinebench_s": 600,
        "prime95_min_s": 720,
        "prime95_max_s": 1500,
        "prime95_no_stapm_s": 1200,
        "furmark_min_s": 480,
        "furmark_max_s": 900,
        "cooldown_max_s": 300,
        "steady_window_s": 180,
        "awaiting_timeout_s": 1800,   # no game/finish choice for this long -> session finishes
        "game_max_s": 10800,          # safety cap for one game test
    },
    "thresholds": {
        "limit_active_pct": 98,
        "power_stability_pct": 2,
        "temp_slope_c_per_min": 0.1,
        "idle_temp_slope_c_per_min": 0.2,
        "idle_power_cv": 0.10,
        "cooldown_delta_c": 3.0,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged over ``base``."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path) if path else CONFIG_PATH
    try:
        with open(p, "r", encoding="utf-8") as fh:
            user = json.load(fh)
    except (OSError, ValueError):
        user = {}
    return deep_merge(DEFAULTS, user if isinstance(user, dict) else {})


def save_config(cfg: dict[str, Any], path: Path | str | None = None) -> Path:
    p = Path(path) if path else CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    os.replace(tmp, p)
    return p


def metrics_cfg(cfg: dict[str, Any]) -> dict[str, float]:
    """Translate the nested app config into the flat keys used by ``throttleid.metrics``."""
    d, th = cfg["durations"], cfg["thresholds"]
    return {
        "prime95_min_s": d["prime95_min_s"], "prime95_max_s": d["prime95_max_s"],
        "furmark_min_s": d["furmark_min_s"], "furmark_max_s": d["furmark_max_s"],
        "window_s": d["steady_window_s"], "no_stapm_after_s": d["prime95_no_stapm_s"],
        "idle_min_s": d["idle_min_s"],
        "power_tol": th["power_stability_pct"] / 100.0,
        "slope_max_c_per_min": th["temp_slope_c_per_min"],
        "limit_pct": th["limit_active_pct"],
        "idle_slope_max_c_per_min": th["idle_temp_slope_c_per_min"],
        "idle_power_cv_max": th["idle_power_cv"],
        "cooldown_margin_c": th["cooldown_delta_c"],
    }


# ---------------------------------------------------------------- auto-detect

_TARGETS = {
    "cinebench": "cinebench.exe",
    "prime95": "prime95.exe",
    "furmark": "furmark.exe",
}
_MAX_DEPTH = 4


def _search_roots() -> list[Path]:
    env = os.environ
    candidates = [
        env.get("ProgramFiles"),
        env.get("ProgramFiles(x86)"),
        os.path.join(env["LOCALAPPDATA"], "Programs") if env.get("LOCALAPPDATA") else None,
    ]
    home = env.get("USERPROFILE")
    if home:
        candidates += [os.path.join(home, d) for d in ("Downloads", "Desktop", "Documents")]
    seen: set[str] = set()
    roots: list[Path] = []
    for c in candidates:
        if c and c.lower() not in seen and os.path.isdir(c):
            seen.add(c.lower())
            roots.append(Path(c))
    return roots


def _scan(root: str, found: dict[str, str | None], depth: int) -> None:
    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError:
        return
    subdirs: list[str] = []
    for e in entries:
        try:
            if e.is_file(follow_symlinks=False):
                kind = next((k for k, n in _TARGETS.items() if e.name.lower() == n), None)
                if kind and not found[kind]:
                    found[kind] = e.path
            elif depth < _MAX_DEPTH and e.is_dir(follow_symlinks=False):
                subdirs.append(e.path)
        except OSError:
            continue
    if all(found.values()):
        return
    for d in subdirs:
        _scan(d, found, depth + 1)
        if all(found.values()):
            return


def autodetect_tools() -> dict[str, str | None]:
    """Search common install folders for the stress tools; None when not found."""
    found: dict[str, str | None] = {k: None for k in _TARGETS}
    for root in _search_roots():
        _scan(str(root), found, 0)
        if all(found.values()):
            break
    return found
