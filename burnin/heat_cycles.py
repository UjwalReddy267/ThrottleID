"""Heat-cycle burn-in for a new phase-change pad (e.g. PTM7950). Separate from the ThrottleID app.

Each cycle: Cinebench R23 multi-core for --cpu-min, then FurMark for --gpu-min, then idle for --rest-min.
(Not both at once: on this laptop the shared power budget then holds the CPU near 35 W / 75 degC, so the
CPU pad would barely be heated; one at a time, each die runs at its full power.)
HWiNFO is sampled at 1 Hz for the whole cycle into burnin/<run>/cycle_<n>.csv (HWiNFO CSV format,
opens in the CSV Plotter / CPU checker pages). After each cycle the last 5 min of each load phase (CPU
signals from the Cinebench phase, GPU signals from the FurMark phase) and the last minute of rest are summarised into summary.md / summary.json and compared with the
previous cycle. Stops after --max-cycles, or earlier (never before --min-cycles) once two cycles in a
row changed by no more than the stability thresholds.

    ./venv/Scripts/python.exe burnin/heat_cycles.py [--max-cycles 5] [--cpu-min 10] [--gpu-min 10] [--rest-min 25]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from throttleid import config as cfgmod  # noqa: E402
from throttleid import metrics as M  # noqa: E402
from throttleid.csvlog import HWiNFOCsvWriter  # noqa: E402
from throttleid.hwinfo_sm import HWiNFOReader, unique_columns  # noqa: E402
from throttleid.loads import make_load  # noqa: E402

STEADY_S = 300   # judge the load on its last 5 minutes
REST_TAIL_S = 60
# (key, label, column candidates, unit, load phase it is judged in)
SIGNALS = [
    ("cpu_tctl", "CPU Tctl", M.CPU_TCTL, "°C", "load_cpu"),
    ("cpu_power", "CPU package power", (M.CPU_POWER,), "W", "load_cpu"),
    ("cpu_clock", "CPU effective clock", (M.CPU_CLOCK,), "MHz", "load_cpu"),
    ("cpu_thermal_pct", "CPU thermal limit", (M.LIMITERS["thermal"],), "%", "load_cpu"),
    ("gpu_temp", "GPU temp", (M.GPU_TEMP,), "°C", "load_gpu"),
    ("gpu_hotspot", "GPU hot spot", (M.GPU_HOTSPOT,), "°C", "load_gpu"),
    ("gpu_memj", "GPU mem junction", (M.GPU_MEMJ,), "°C", "load_gpu"),
    ("gpu_power", "GPU power", (M.GPU_POWER,), "W", "load_gpu"),
    ("gpu_clock", "GPU clock", (M.GPU_CLOCK,), "MHz", "load_gpu"),
]
# a cycle is "the same" as the previous one when every change is within these
STABLE = {"cpu_tctl": 1.0, "gpu_temp": 1.0, "gpu_hotspot": 1.5, "cpu_power_pct": 2.0, "gpu_power_pct": 2.0}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


class Recorder:
    """1 Hz HWiNFO sampler writing one HWiNFO-format CSV; keeps rows in memory for the summary."""

    def __init__(self, reader: HWiNFOReader, path: Path) -> None:
        self.reader, self.path = reader, path
        self.writer: HWiNFOCsvWriter | None = None
        self.names: list[str] = []
        self.rows: list[list[float]] = []
        self.t: list[float] = []
        self.phase: list[str] = []
        self.t0 = time.monotonic()

    def sample(self, phase: str) -> None:
        snap = self.reader.read()
        if self.writer is None:
            self.names = unique_columns(list(snap.columns))
            self.writer = HWiNFOCsvWriter(self.path, snap.columns, snap.units, snap.sensor_names)
            self.writer.__enter__()
        by = dict(zip(unique_columns(list(snap.columns)), snap.values))
        vals = [by.get(n, float("nan")) for n in self.names]
        self.writer.write(datetime.now(), vals)
        self.rows.append(vals)
        self.t.append(time.monotonic() - self.t0)
        self.phase.append(phase)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.__exit__(None, None, None)
            self.writer = None

    def series(self, cols: tuple[str, ...]) -> np.ndarray | None:
        for c in cols:
            if c in self.names:
                i = self.names.index(c)
                return np.array([r[i] for r in self.rows], dtype=float)
        return None


def run_for(rec: Recorder, seconds: float, phase: str, loads: list | None = None) -> None:
    end = time.monotonic() + seconds
    next_t = time.monotonic()
    warned = False
    while time.monotonic() < end:
        try:
            rec.sample(phase)
        except Exception as exc:  # HWiNFO hiccup: keep going
            log(f"sample failed: {exc}")
        if loads and not warned and not all(ld.is_running() for ld in loads):
            log("warning: a load exited early: " + ", ".join(type(ld).__name__ for ld in loads if not ld.is_running()))
            warned = True
        next_t += 1.0
        time.sleep(max(0.0, next_t - time.monotonic()))


def _tail(t: np.ndarray, ph: np.ndarray, phase: str, seconds: float) -> np.ndarray:
    pt = t[ph == phase]
    return (ph == phase) & (t >= (pt.max() - seconds if pt.size else 0))


def summarise(rec: Recorder) -> dict:
    t = np.array(rec.t)
    ph = np.array(rec.phase)
    tail = _tail(t, ph, "rest", REST_TAIL_S)
    out: dict = {"load": {}, "rest_end": {}}
    for key, _label, cols, _u, phase in SIGNALS:
        a = rec.series(cols)
        if a is None:
            continue
        steady = _tail(t, ph, phase, STEADY_S)
        for part, m, fn in (("load", steady, np.nanmedian), ("rest_end", tail, np.nanmedian)):
            v = a[m]
            v = v[np.isfinite(v)]
            if v.size:
                out[part][key] = float(fn(v))
        v = a[steady]
        v = v[np.isfinite(v)]
        if v.size:
            out["load"][key + "_max"] = float(v.max())
    return out


def deltas(prev: dict, cur: dict) -> dict[str, float]:
    d: dict[str, float] = {}
    for k in ("cpu_tctl", "gpu_temp", "gpu_hotspot", "gpu_memj"):
        if k in prev["load"] and k in cur["load"]:
            d[k] = cur["load"][k] - prev["load"][k]
    for k in ("cpu_power", "gpu_power", "cpu_clock", "gpu_clock"):
        a, b = prev["load"].get(k), cur["load"].get(k)
        if a and b:
            d[k + "_pct"] = 100.0 * (b - a) / a
    return d


def stable(d: dict[str, float]) -> bool:
    return bool(d) and all(abs(d.get(k, 0.0)) <= lim for k, lim in STABLE.items())


def fmt(v: float | None, unit: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.0f} {unit}" if unit in ("MHz", "W") else f"{v:.1f} {unit}"


def write_summary(run_dir: Path, results: list[dict], meta: dict) -> None:
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "cycles": results}, indent=2), "utf-8")
    lines = [f"# Heat-cycle burn-in {meta['started']}", "",
             f"Each cycle: Cinebench R23 multi {meta['cpu_min']} min, then FurMark {meta['gpu_min']} min, then rest "
             f"{meta['rest_min']} min. CPU values are medians of the last {STEADY_S // 60} min of Cinebench, GPU values "
             f"of the last {STEADY_S // 60} min of FurMark; 'after rest' values are the last minute of rest.", "",
             "| Cycle | " + " | ".join(lbl for _k, lbl, _c, _u, _ph in SIGNALS) + " | CPU Tctl after rest | GPU temp after rest |",
             "|---|" + "---|" * (len(SIGNALS) + 2)]
    for r in results:
        s = r["summary"]
        cells = [fmt(s["load"].get(k), u) for k, _l, _c, u, _ph in SIGNALS]
        cells += [fmt(s["rest_end"].get("cpu_tctl"), "°C"), fmt(s["rest_end"].get("gpu_temp"), "°C")]
        lines.append(f"| {r['cycle']} | " + " | ".join(cells) + " |")
    lines += ["", "Change vs previous cycle (temps in °C, power/clock in %):", ""]
    for r in results[1:]:
        d = r["delta"]
        lines.append(f"- cycle {r['cycle']}: " + ", ".join(f"{k} {v:+.1f}" for k, v in d.items())
                     + ("  (stable)" if r.get("stable") else ""))
    if meta.get("stopped"):
        lines += ["", f"Stopped: {meta['stopped']}"]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", "utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cycles", type=int, default=5)
    ap.add_argument("--min-cycles", type=int, default=3)
    ap.add_argument("--cpu-min", type=float, default=10)
    ap.add_argument("--gpu-min", type=float, default=10)
    ap.add_argument("--rest-min", type=float, default=25)
    ap.add_argument("--out", default=str(ROOT / "burnin"))
    a = ap.parse_args()
    cfg = cfgmod.load_config()
    run_dir = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M")
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started": datetime.now().isoformat(timespec="seconds"), "cpu_min": a.cpu_min, "gpu_min": a.gpu_min,
            "rest_min": a.rest_min, "max_cycles": a.max_cycles, "dir": str(run_dir)}
    log(f"logs -> {run_dir}")
    reader = HWiNFOReader()
    results: list[dict] = []
    stable_streak = 0
    try:
        for n in range(1, a.max_cycles + 1):
            rec = Recorder(reader, run_dir / f"cycle_{n}.csv")
            for phase, kind, minutes in (("load_cpu", "cinebench", a.cpu_min), ("load_gpu", "furmark", a.gpu_min)):
                load = make_load(kind, cfg, duration_s=minutes * 60)
                log(f"cycle {n}: {kind} {minutes:g} min")
                try:
                    load.start()
                    run_for(rec, minutes * 60, phase, [load])
                finally:
                    load.stop()
            log(f"cycle {n}: rest {a.rest_min:g} min")
            run_for(rec, a.rest_min * 60, "rest")
            rec.close()
            s = summarise(rec)
            entry = {"cycle": n, "summary": s, "csv": rec.path.name}
            if results:
                d = deltas(results[-1]["summary"], s)
                entry["delta"], entry["stable"] = d, stable(d)
                stable_streak = stable_streak + 1 if entry["stable"] else 0
            results.append(entry)
            ld_ = s["load"]
            log(f"cycle {n} done: CPU {fmt(ld_.get('cpu_tctl'), '°C')} @ {fmt(ld_.get('cpu_power'), 'W')}, "
                f"GPU {fmt(ld_.get('gpu_temp'), '°C')} / hot spot {fmt(ld_.get('gpu_hotspot'), '°C')} @ "
                f"{fmt(ld_.get('gpu_power'), 'W')}" + (f"; delta {entry['delta']}" if "delta" in entry else ""))
            write_summary(run_dir, results, meta)
            if n >= a.min_cycles and stable_streak >= 2:
                meta["stopped"] = f"two cycles in a row changed less than the thresholds after cycle {n}"
                break
        else:
            meta["stopped"] = f"maximum of {a.max_cycles} cycles done"
    except KeyboardInterrupt:
        meta["stopped"] = "interrupted"
    finally:
        reader.close()
        write_summary(run_dir, results, meta)
        log(f"finished: {meta.get('stopped')}; summary -> {run_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
