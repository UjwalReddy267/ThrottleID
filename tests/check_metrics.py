"""Run: venv/Scripts/python.exe tests/check_metrics.py  (from the project root)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from throttleid import metrics as m  # noqa: E402

FILES = ROOT / "files"


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(FILES / name, encoding="windows-1252", skipfooter=2, engine="python",
                     true_values=["Yes"], false_values=["No"])
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], dayfirst=True, errors="coerce")
    df["t_s"] = (ts - ts.iloc[0]).dt.total_seconds()
    for c in df.columns.drop(["Date", "Time", "t_s"]):
        if df[c].dtype != bool:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop(columns=["Date", "Time"])


def near(val: float, exp: float, tol: float = 0.05) -> bool:
    return abs(val - exp) <= tol * exp


CPU_FILES = ["Cinebench_10_min_pre.CSV", "Cinbench_10_min_post.CSV", "17-11-2026_cinebench_10_min.CSV",
             "cinebench_30_min.CSV", "Balanced_30_min.CSV"]
KEYS = ["sustained_power_w", "watts_at_tjmax_w", "burst_power_w", "sustained_clock_mhz", "time_to_thermal_limit_s",
        "time_to_stapm_s", "limiter_share_thermal_pct", "limiter_share_stapm_pct", "tctl_max_c",
        "tjmax_headroom_c", "clock_per_watt_mhz_per_w", "freq_limit_utilisation_pct", "core_clock_spread_mhz",
        "core_temp_spread_c", "vrm_max_c"]


def cpu_table() -> dict[str, dict]:
    res = {f: m.compute_cpu_metrics(load(f)) for f in CPU_FILES}
    print(f"{'metric':32s}" + "".join(f"{f[:14]:>16s}" for f in CPU_FILES))
    for k in KEYS:
        print(f"{k:32s}" + "".join(f"{res[f][k][0]:16.1f}" if k in res[f] else f"{'-':>16s}" for f in CPU_FILES))
    extra = sorted({k for r in res.values() for k in r} - set(KEYS))
    print("other metrics:", ", ".join(extra))
    return res


def check_cpu(res: dict[str, dict]) -> None:
    pre, post, r17, c30, bal = (res[f] for f in CPU_FILES)
    assert near(pre["sustained_power_w"][0], 37, 0.08) or near(pre["watts_at_tjmax_w"][0], 37, 0.08), pre
    assert near(post["sustained_power_w"][0], 85, 0.08) or near(post["watts_at_tjmax_w"][0], 85, 0.08), post
    assert near(r17["sustained_power_w"][0], 68, 0.08) or near(r17["watts_at_tjmax_w"][0], 68, 0.08), r17
    assert near(c30["time_to_stapm_s"][0], 905, 0.05), c30["time_to_stapm_s"]
    assert near(bal["time_to_stapm_s"][0], 556, 0.05), bal["time_to_stapm_s"]
    assert "time_to_stapm_s" not in r17
    for f, r in res.items():
        assert r["time_to_thermal_limit_s"][0] <= 15, (f, r["time_to_thermal_limit_s"])


def live_sim() -> None:
    df = load("cinebench_30_min.CSV")
    state: dict = {}
    stop_at = None
    print("\nLive simulation (cinebench_30_min, kind=prime95, every 10th row):")
    for i in range(10, len(df), 10):
        part = df.iloc[:i]
        for t, kind, msg in m.detect_events(part, state):
            print(f"  event t={t:7.1f}s  {kind:14s} {msg}")
        stop, why = m.should_stop(part, "prime95", None, float(part["t_s"].iloc[-1]))
        if stop:
            stop_at = float(part["t_s"].iloc[-1])
            print(f"  STOP  t={stop_at:7.1f}s  {why}")
            break
    assert stop_at is not None and 1085 - 20 <= stop_at <= 1500, stop_at
    assert m.should_stop(df, "cinebench", None, 9999) == (False, "")
    assert m.should_stop(df.iloc[:60], "prime95", None, 60) == (False, "")
    assert m.should_stop(df.iloc[:60], "prime95", None, 1600)[0]
    assert {"load_start", "thermal_limit", "stapm_engaged"} <= state["fired"], state["fired"]


def gpu_check() -> None:
    g = m.compute_gpu_metrics(load("Cyberpunk_17-11-2026.CSV"))
    print("\nGPU metrics (Cyberpunk_17-11-2026):")
    for k, (v, u) in g.items():
        print(f"  {k:36s}{v:10.1f} {u}")
    assert 30 < g["gpu_sustained_power_w"][0] < 250 and 40 < g["gpu_temp_max_c"][0] < 100
    assert g["gpu_hotspot_max_c"][0] >= g["gpu_temp_max_c"][0] and "gpu_limit_share_power_pct" in g


def misc_check() -> None:
    empty = pd.DataFrame({"t_s": [0.0, 1.0, 2.0]})
    assert m.compute_cpu_metrics(empty) == {} and m.compute_gpu_metrics(empty) == {}
    assert m.detect_events(empty, {}) == [] and m.should_stop(empty, "furmark", None, 100) == (False, "")
    assert not m.idle_settled(empty) and not m.cooled_down(empty, 40.0)
    df = load("cinebench_30_min.CSV")
    idle = m.compute_idle_metrics(df.iloc[:5])
    print("\nidle:", idle)
    assert "idle_tctl_c" in idle
    tail = df.iloc[-150:].reset_index(drop=True)
    tail["t_s"] -= tail["t_s"].iloc[0]
    print("cooldown:", m.compute_cooldown_metrics(tail, idle["idle_tctl_c"][0]))
    print("idle_settled(first 150 rows):", m.idle_settled(df.iloc[:150]))


if __name__ == "__main__":
    r = cpu_table()
    check_cpu(r)
    live_sim()
    gpu_check()
    misc_check()
    print("\nALL OK")
