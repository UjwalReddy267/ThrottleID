"""Plain-assert check of hwinfo_sm against sim. Run: venv/Scripts/python.exe tests/check_hwinfo_sm.py"""
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from throttleid.hwinfo_sm import DEFAULT_MAPPING, HWiNFONotAvailable, HWiNFOReader, unique_columns
from throttleid.sim import SharedMemorySimulator, load_log

CSV = ROOT / "files" / "17-11-2026_cinebench_1_run.CSV"
MAPPING = r"Local\ThrottleID_TEST"


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def main() -> None:
    raw_cols, sensors, data = load_log(CSV)
    assert len(raw_cols) == data.shape[1] == len(sensors)

    # missing mapping / HWiNFO not running
    for name in (r"Local\ThrottleID_DOES_NOT_EXIST", DEFAULT_MAPPING):
        try:
            HWiNFOReader(name).open()
        except HWiNFONotAvailable as e:
            print(f"OK not available: {name}: {e}")
        else:
            print(f"NOTE: {name} exists (HWiNFO running?)")
            if name != DEFAULT_MAPPING:
                raise AssertionError("nonexistent mapping opened")

    with SharedMemorySimulator(CSV, MAPPING, speed=200.0) as sim:
        sim.start()
        reader = HWiNFOReader(MAPPING)
        reader.open()
        s = reader.read()
        assert s.columns == raw_cols, "columns differ from CSV header"
        assert s.sensor_names == sensors
        assert len(s.values) == len(raw_cols) == len(s.units)
        assert "CPU (Tctl/Tdie) [°C]" in s.columns and "°" in "CPU (Tctl/Tdie) [°C]"

        # values match some CSV row; wait for sim to finish then compare to the last row
        deadline = time.time() + 30
        while sim.is_running() and time.time() < deadline:
            time.sleep(0.05)
        assert not sim.is_running()
        s_end = reader.read()
        last = data[-1]
        assert all(same(a, b) for a, b in zip(s_end.values, last)), "final row mismatch"
        k = s_end.columns.index("CPU (Tctl/Tdie) [°C]")
        assert same(s_end.values[k], data[-1][k])

        # explicit row write and poll_time update
        sim.write_row(3)
        s3 = reader.read()
        assert all(same(a, b) for a, b in zip(s3.values, data[3]))
        t0 = s3.poll_time
        assert abs(t0 - time.time()) < 5
        time.sleep(1.2)
        sim.write_row(4)
        assert reader.read().poll_time > t0, "poll_time did not advance"

        # unique_columns matches pandas dedup
        pd_cols = list(pd.read_csv(CSV, encoding="windows-1252", skipfooter=2, engine="python").columns)
        pd_cols = [c for c in pd_cols if not c.startswith("Unnamed")][2:]
        mine = unique_columns(s.columns)
        assert mine == pd_cols, [(a, b) for a, b in zip(mine, pd_cols) if a != b][:5]
        print(f"dups handled: {sum(1 for c in mine if '.' in c.rsplit(' [', 1)[-1] or c[-2:-1] == '.')}")

        reader.close()

    # after simulator closes, mapping is gone
    try:
        HWiNFOReader(MAPPING).open()
    except HWiNFONotAvailable:
        pass
    else:
        raise AssertionError("mapping still open after close")
    print(f"ALL OK: {len(raw_cols)} columns, {len(data)} rows")


if __name__ == "__main__":
    main()
