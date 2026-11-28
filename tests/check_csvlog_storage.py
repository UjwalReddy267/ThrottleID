"""Plain-assert checks for throttleid.csvlog and throttleid.storage."""
import csv
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from throttleid import csvlog, storage  # noqa: E402

SAMPLE = ROOT / "files" / "17-11-2026_cinebench_1_run.CSV"
STD = dict(encoding="windows-1252", skipfooter=2, engine="python",
           true_values=["Yes"], false_values=["No"])


def sample_meta(path: Path):
    lines = path.read_bytes().decode("windows-1252").split("\n")
    header = next(csv.reader([lines[0]]))[2:-1]
    sensors = lines[-2].split(",")[2:-1]
    units = ["Yes/No" if c.endswith("[Yes/No]") else "" for c in header]
    return header, units, sensors, pd.read_csv(path, **STD)


def check_csv(tmp: Path) -> None:
    header, units, sensors, orig = sample_meta(SAMPLE)
    full = csvlog.load_hwinfo_csv(SAMPLE)
    assert len(full) == len(orig) and "t_s" in full.columns
    assert list(full.columns[:-1]) == header, "load_hwinfo_csv columns"
    assert full["t_s"].iloc[0] == 0 and full["t_s"].is_monotonic_increasing

    out = tmp / "rewrite.csv"
    w = csvlog.HWiNFOCsvWriter(out, header, units, sensors)
    for ts, row in zip(full.index, full[header].to_numpy(dtype=float)):
        w.write(ts.to_pydatetime(), list(row))
    w.close()

    new = pd.read_csv(out, **STD)
    assert list(new.columns) == list(orig.columns), "same columns"
    assert len(new) == len(orig)
    assert (new["Date"] == orig["Date"]).all() and (new["Time"] == orig["Time"]).all()
    for c in orig.columns[2:]:
        a, b = orig[c], new[c]
        if a.dtype == object or b.dtype == object:
            assert (a.astype(str) == b.astype(str)).all(), c
        else:
            assert np.allclose(a.astype(float), b.astype(float), atol=1e-3, equal_nan=True), c

    ob = SAMPLE.read_bytes().split(b"\n")
    nb = out.read_bytes().split(b"\n")
    assert ob[0] == nb[0], "header line identical"
    # HWiNFO keeps per-unit trailing zeros (1.100, 2728.0); we trim them, so compare as numbers.
    of, nf = ob[1].decode().split(","), nb[1].decode().split(",")
    assert of[:2] == nf[:2] and len(of) == len(nf) and of[-1] == nf[-1] == ""
    assert all(a == b or (a and float(a) == float(b)) for a, b in zip(of[2:], nf[2:])), "row 1"
    assert ob[-3:] == nb[-3:], "footer identical"
    assert b"\r" not in out.read_bytes()
    print("rewrite byte-identical:", out.read_bytes() == SAMPLE.read_bytes())

    live = tmp / "live.csv"
    w = csvlog.HWiNFOCsvWriter(live, header, units, sensors)
    t0 = datetime(2026, 3, 5, 9, 0, 0, 500000)
    n = 7
    for i in range(n):
        w.write(t0 + timedelta(seconds=2 * i), [float(i)] * len(header))
    got = csvlog.load_hwinfo_csv(live)  # still open, no footer
    assert len(got) == n, len(got)
    assert got["t_s"].iloc[-1] == 2 * (n - 1)
    assert live.read_text("windows-1252").split("\n")[1].startswith("5.3.2026,9:0:0.500,")
    w.close()
    assert len(csvlog.load_hwinfo_csv(live)) == n, "closed file keeps all rows"

    assert csvlog.format_value(float("nan"), "") == ""
    assert csvlog.format_value(1.5, "") == "1.5" and csvlog.format_value(3.0, "") == "3"
    assert csvlog.format_value(1, "Yes/No") == "Yes" and csvlog.format_value(0, "Yes/No") == "No"
    deg = csvlog.HWiNFOCsvWriter(tmp / "deg.csv", ["T [°C]"], [""], ["s"])
    deg.close()
    assert b"\xb0C" in (tmp / "deg.csv").read_bytes()


def check_storage(tmp: Path) -> None:
    db = tmp / "sub" / "t.db"
    conn = storage.connect(db)
    storage.connect(db).close()  # idempotent schema
    assert conn.execute("PRAGMA journal_mode").fetchone()["journal_mode"] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()["foreign_keys"] == 1

    s1 = storage.create_session(conn, "Balanced", 22.5, True, "n")
    s = storage.get_session(conn, s1)
    assert s["status"] == "running" and s["on_ac"] == 1 and s["ambient_c"] == 22.5
    assert not storage.abort_requested(conn, s1)
    storage.request_abort(conn, s1)
    assert storage.abort_requested(conn, s1)
    assert not storage.abort_requested(conn, 9999)

    rp = storage.rel_path(tmp / "d" / "runs" / "1" / "a.csv", tmp / "d")
    assert rp == "runs/1/a.csv"
    assert storage.abs_path(rp, tmp / "d") == tmp / "d" / "runs" / "1" / "a.csv"

    t1 = storage.create_test(conn, s1, "cinebench", rp)
    storage.add_event(conn, t1, 3.5, "thermal_limit", "hit")
    storage.add_event(conn, t1, 1.0, "load_start")
    storage.set_metrics(conn, t1, {"watts_at_tjmax": (60.0, "W"), "x": (None, "")})
    storage.set_metrics(conn, t1, {"watts_at_tjmax": (61.0, "W")})  # upsert
    storage.finish_test(conn, t1, "done", "process exit", 1234.0)
    assert [e["kind"] for e in storage.get_events(conn, t1)] == ["thermal_limit", "load_start"]
    assert storage.get_metrics(conn, t1)["watts_at_tjmax"] == {"value": 61.0, "unit": "W"}
    tests = storage.get_tests(conn, s1)
    assert tests[0]["score"] == 1234.0 and tests[0]["csv_path"] == rp
    storage.finish_session(conn, s1, "aborted")
    assert storage.get_session(conn, s1)["status"] == "aborted"

    s2 = storage.create_session(conn)
    t2 = storage.create_test(conn, s2, "cinebench")
    t3 = storage.create_test(conn, s2, "prime95")
    for t, v in ((t2, 70.0), (t3, 99.0)):
        storage.set_metrics(conn, t, {"watts_at_tjmax": (v, "W")})
    conn.execute("UPDATE tests SET started_at='2020-01-01T00:00:00' WHERE id=?", (t2,))
    conn.commit()
    hist = storage.metric_history(conn, "watts_at_tjmax", "cinebench")
    assert [(h["test_id"], h["value"]) for h in hist] == [(t2, 70.0), (t1, 61.0)], hist
    assert set(hist[0]) == {"session_id", "test_id", "started_at", "value"}
    assert [x["id"] for x in storage.list_sessions(conn)] == [s2, s1]
    conn.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        check_csv(Path(d))
        check_storage(Path(d))
    print("OK")


if __name__ == "__main__":
    main()
