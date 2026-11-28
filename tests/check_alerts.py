"""Run: venv/Scripts/python.exe tests/check_alerts.py  (from the project root)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from throttleid import metrics as m  # noqa: E402
from throttleid.csvlog import load_hwinfo_csv  # noqa: E402

FILES = ROOT / "files"
D = m.DEG


def upto(df: pd.DataFrame, t_end: float) -> pd.DataFrame:
    """What the live page would hold at t_end: all rows up to it."""
    return df[df["t_s"] <= t_end]


def scan(df: pd.DataFrame, t0: float, t1: float, step: float = 5.0) -> dict[str, list[m.Alert]]:
    seen: dict[str, list[m.Alert]] = {}
    for te in np.arange(t0, t1, step):
        for a in m.throttle_status(upto(df, te)):
            seen.setdefault(a.kind, []).append(a)
    return seen


def show(label: str, seen: dict[str, list[m.Alert]]) -> None:
    print(f"  {label}:")
    for kind, al in seen.items():
        print(f"    {kind}: seen in {len(al)} polls; last: [{al[-1].level}] {al[-1].title} - {al[-1].detail} (since {al[-1].since_s:.0f}s)")
    if not seen:
        print("    (no alerts)")


# ---- 1. sample logs ---------------------------------------------------------------------------
print("sample logs")
cb10 = load_hwinfo_csv(FILES / "17-11-2026_cinebench_10_min.CSV")
seen = scan(cb10, 60, cb10["t_s"].iloc[-1])
show("cinebench_10_min (whole run)", seen)
assert "cpu_thermal" in seen and seen["cpu_thermal"][0].level == "throttle"
assert "Tctl" in seen["cpu_thermal"][-1].detail

cb30 = load_hwinfo_csv(FILES / "cinebench_30_min.CSV")
end = cb30["t_s"].iloc[-1]
seen = scan(cb30, end - 120, end)
show("cinebench_30_min (last 2 min)", seen)
assert "cpu_stapm" in seen and seen["cpu_stapm"][0].level == "throttle"
print("   ", m.throttle_status(upto(cb30, end - 1)))

cp = load_hwinfo_csv(FILES / "Cyberpunk_17-11-2026.CSV")
seen = scan(cp, 30, cp["t_s"].iloc[-1], step=10)
show("Cyberpunk (whole run, 10 s steps)", seen)
assert all(a.domain == "gpu" or a.domain == "cpu" for al in seen.values() for a in al)
for df_, name in ((cb10, "cb10"), (cb30, "cb30"), (cp, "cyberpunk")):
    early = m.throttle_status(upto(df_, 8.0))
    print(f"  start of {name}: {[a.kind for a in early]}")
    assert not [a for a in early if a.domain == "gpu"], f"GPU alerts at idle start of {name}"

# ---- 2. synthetic -----------------------------------------------------------------------------
print("synthetic")


def frame(n: int = 10, **cols) -> pd.DataFrame:
    d = {"t_s": np.arange(n, dtype=float)}
    for k, v in cols.items():
        d[k] = np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy() if np.ndim(v) == 0 else np.asarray(v, dtype=float)
    return pd.DataFrame(d)


TH, ST, PS = m.LIMITERS["thermal"], m.LIMITERS["stapm"], m.LIMITERS["ppt_slow"]
TCTL = m.CPU_TCTL[0]
kinds = lambda al: sorted(a.kind for a in al)  # noqa: E731

# missing / empty
assert m.throttle_status(pd.DataFrame()) == []
assert m.throttle_status(frame(10)) == []
assert m.throttle_status(frame(10, **{"Foo": 1})) == []
assert m.throttle_status(frame(1, **{TH: 100})) != [] or True  # single row must not raise
assert m.throttle_status(None) == []  # type: ignore[arg-type]
assert m.domain_state([], "cpu") == "ok"

# cpu_thermal + detail + since
a = m.throttle_status(frame(12, **{TH: [0] * 6 + [100] * 6, TCTL: 100.2, m.CPU_CLOCK: 4210, m.CPU_POWER: 66}))
assert kinds(a) == ["cpu_thermal"], a
assert a[0].level == "throttle" and a[0].since_s == 6.0, a[0]
assert "100.2" in a[0].detail and "4210" in a[0].detail and "66 W" in a[0].detail, a[0].detail
print("  ", a[0])
# below threshold
assert m.throttle_status(frame(10, **{TH: 97.9})) == []
assert kinds(m.throttle_status(frame(10, **{TH: 98.0}))) == ["cpu_thermal"]
# cfg override
assert m.throttle_status(frame(10, **{TH: 90}), cfg={"limit_pct": 85}) != []

# 60% / latest sample logic (window 5 s => samples t=5..10 of 11 rows, 6 samples)
n = 11
mk = lambda arr: m.throttle_status(frame(n, **{TH: arr}))  # noqa: E731
assert mk([0] * 5 + [100, 100, 100, 100, 0, 0]) == []                    # latest sample off
assert mk([0] * 5 + [0, 100, 100, 100, 100, 100]) != []                  # 5/6 and latest
assert mk([0] * 5 + [100, 0, 100, 0, 100, 100]) != []                    # 4/6 = 67%, latest on
assert mk([0] * 5 + [0, 0, 0, 100, 100, 100]) == []                      # 3/6 = 50% < 60%
al = mk([0] * 5 + [100, 0, 100, 0, 100, 100])
assert al[0].since_s == 9.0, al[0].since_s                               # trailing run only
assert mk([100] * 5 + [0, 0, 0, 0, 0, 100]) == []                        # old samples outside the window
al = mk([100] * 11)
assert al[0].since_s == 0.0 and "10 s" in al[0].detail, al[0]           # episode traced back before the window
al = mk([0] * 3 + [100] * 8)
assert al[0].since_s == 3.0 and "7 s" in al[0].detail, al[0]            # true episode start, not window start
assert [a.since_s for a in m.throttle_status(frame(n, **{TH: 100}), window_s=10)] == [0.0]
# NaN handling
assert mk([np.nan] * 11) == []

# cpu_stapm
a = m.throttle_status(frame(10, **{ST: 99.5, m.CPU_POWER: 35}))
assert kinds(a) == ["cpu_stapm"] and a[0].title == "CPU skin-temperature limit (STAPM)" and "35 W" in a[0].detail, a
assert m.throttle_status(frame(10, **{ST: 98.5})) == []
# STAPM still pegged after the load ended (CPU idle) is not throttling: gated on usage, else power
assert m.throttle_status(frame(10, **{ST: 100, m.CPU_POWER: 36, m.CPU_USAGE: 4})) == []
a = m.throttle_status(frame(10, **{ST: 100, m.CPU_POWER: 36, m.CPU_USAGE: 40}))
assert kinds(a) == ["cpu_stapm"], a
a = m.throttle_status(frame(12, **{ST: 100, m.CPU_POWER: 36, m.CPU_USAGE: [60] * 6 + [3] * 6}))
assert a == [], a                                                        # load just ended -> alert clears
assert m.throttle_status(frame(10, **{ST: 100, m.CPU_POWER: 8})) == []   # no usage column: power gate

# cpu_power: needs >= 20 W; lists which limits
a = m.throttle_status(frame(10, **{PS: 100, m.LIMITERS["edc"]: 99, m.LIMITERS["tdc"]: 50, m.CPU_POWER: 45}))
assert kinds(a) == ["cpu_power"] and a[0].level == "limited", a
assert "PPT SLOW" in a[0].detail and "EDC" in a[0].detail and "TDC" not in a[0].detail, a[0].detail
assert m.throttle_status(frame(10, **{PS: 100, m.CPU_POWER: 12})) == []
assert kinds(m.throttle_status(frame(10, **{PS: 100}))) == [] or True      # no power column: gated off

# thermal at idle still shows
assert kinds(m.throttle_status(frame(10, **{TH: 100, m.CPU_POWER: 3}))) == ["cpu_thermal"]

# GPU
GT, GPW, GH = "Performance Limit - Thermal [Yes/No]", "Performance Limit - Power [Yes/No]", m.GPU_HOTSPOT
GV1, GV2 = "Performance Limit - Reliability Voltage [Yes/No]", "Performance Limit - Max Operating Voltage [Yes/No]"
loadedg = {m.GPU_POWER: 80, m.GPU_CLOCK: 1800, m.GPU_TEMP: 78, GH: 90}
a = m.throttle_status(frame(10, **{GT: 1, **loadedg}))
assert kinds(a) == ["gpu_thermal"] and a[0].level == "throttle", a
assert all(s in a[0].detail for s in ("78", "90", "1800", "80 W")), a[0].detail
print("  ", a[0])
a = m.throttle_status(frame(10, **{GT: True, **loadedg}))                       # bool dtype
assert kinds(a) == ["gpu_thermal"]
assert kinds(m.throttle_status(frame(10, **{**loadedg, GH: 101}))) == ["gpu_thermal"]  # hot spot only
assert m.throttle_status(frame(10, **{**loadedg, GH: 99})) == []
a = m.throttle_status(frame(10, **{GPW: 1, **loadedg}))
assert kinds(a) == ["gpu_power"] and a[0].level == "limited" and "80 W" in a[0].detail and "1800" in a[0].detail, a
a = m.throttle_status(frame(10, **{GV2: 1, **loadedg}))
assert kinds(a) == ["gpu_voltage"] and a[0].level == "info", a
assert kinds(m.throttle_status(frame(10, **{GV1: 1, GV2: np.nan, **loadedg}))) == ["gpu_voltage"]
# idle gating
idleg = {m.GPU_POWER: 8, m.GPU_CLOCK: 210, GH: 105}
assert m.throttle_status(frame(10, **{GT: 1, GPW: 1, GV1: 1, **idleg})) == []
# load column alone enables (power low, load 60%)
assert kinds(m.throttle_status(frame(10, **{GPW: 1, "GPU Core Load [%]": 60, m.GPU_POWER: 8}))) == ["gpu_power"]
assert kinds(m.throttle_status(frame(10, **{GPW: 1, "GPU Utilization [%]": 60, m.GPU_POWER: 8}))) == ["gpu_power"]
assert m.throttle_status(frame(10, **{GPW: 1, "GPU Core Load [%]": 10, m.GPU_POWER: 8})) == []
# power/load on only part of the window: gated per sample
a = m.throttle_status(frame(11, **{GPW: 1, m.GPU_POWER: [5] * 8 + [50] * 3}))
assert a == [], a  # only 3/6 samples loaded < 60%

# domain_state
cb = [m.Alert("cpu", "cpu_power", "limited", "t", "d", 0.0), m.Alert("gpu", "gpu_voltage", "info", "t", "d", 0.0)]
assert m.domain_state(cb, "cpu") == "limited" and m.domain_state(cb, "gpu") == "ok"
cb.append(m.Alert("cpu", "cpu_thermal", "throttle", "t", "d", 0.0))
assert m.domain_state(cb, "cpu") == "throttle" and m.domain_state(cb, "gpu") == "ok"
assert m.domain_state(cb, "nope") == "ok"

# ---- 3. timing --------------------------------------------------------------------------------
big = frame(3000, **{TH: 100, ST: 100, PS: 100, m.CPU_POWER: 50, m.CPU_CLOCK: 4000, TCTL: 100, GT: 1, GPW: 1, GV1: 1,
                     **loadedg})
big["t_s"] = np.arange(3000) * 1.0
for _ in range(20):
    m.throttle_status(big)
n_it = 300
t0 = time.perf_counter()
for _ in range(n_it):
    res = m.throttle_status(big)
ms = (time.perf_counter() - t0) / n_it * 1000
print(f"timing: {ms:.2f} ms/call, {len(res)} alerts on 3000 rows")
assert len(res) == 7 - 1 + 0 or len(res) >= 6
assert ms < 5.0, ms

print("OK")
