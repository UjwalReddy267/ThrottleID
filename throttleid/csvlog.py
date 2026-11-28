"""Streaming HWiNFO-format CSV writer and a tolerant loader."""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import IO

import pandas as pd

ENCODING = "windows-1252"
YES_NO_UNIT = "Yes/No"


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def format_value(value: float, unit: str) -> str:
    """Format one cell like HWiNFO: empty for NaN, Yes/No for flags, <=3 decimals trimmed."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if unit == YES_NO_UNIT:
        return "Yes" if value else "No"
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def format_timestamp(ts: datetime) -> tuple[str, str]:
    """('d.m.yyyy', 'H:M:S.fff'): HWiNFO zero-pads nothing except milliseconds."""
    date = f"{ts.day}.{ts.month}.{ts.year}"
    return date, f"{ts.hour}:{ts.minute}:{ts.second}.{ts.microsecond // 1000:03d}"


class HWiNFOCsvWriter:
    def __init__(self, path: Path, columns: list[str], units: list[str],
                 sensor_names: list[str]) -> None:
        if not (len(columns) == len(units) == len(sensor_names)):
            raise ValueError("columns, units and sensor_names must have equal length")
        self.path = Path(path)
        self.columns = list(columns)
        self.units = list(units)
        self.sensor_names = list(sensor_names)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._header = "Date,Time," + "".join(_quote(c) + "," for c in self.columns)
        self._fh: IO[str] | None = open(self.path, "w", encoding=ENCODING,
                                        newline="\n", errors="replace")
        self._fh.write(self._header + "\n")
        self._fh.flush()

    def write(self, ts: datetime, values: list[float]) -> None:
        if self._fh is None:
            raise ValueError("writer is closed")
        if len(values) != len(self.columns):
            raise ValueError(f"expected {len(self.columns)} values, got {len(values)}")
        date, time = format_timestamp(ts)
        cells = "".join(format_value(v, u) + "," for v, u in zip(values, self.units))
        self._fh.write(f"{date},{time},{cells}\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is None:
            return
        footer = ",," + "".join(s + "," for s in self.sensor_names)
        self._fh.write(self._header + "\n" + footer + "\n")
        self._fh.flush()
        self._fh.close()
        self._fh = None

    def __enter__(self) -> "HWiNFOCsvWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _has_footer(path: Path) -> bool:
    """True if the last non-empty line is HWiNFO's sensor-name footer (starts with ',,')."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    return bool(lines) and lines[-1].startswith(b",,")


def _pad_time(times: pd.Series) -> pd.Series:
    """'9:5:3.191' -> '09:05:03.191' (HWiNFO does not zero-pad; pandas mis-parses that)."""
    parts = times.str.extract(r"^\s*(\d+):(\d+):(\d+)(?:\.(\d+))?")
    frac = parts[3].fillna("0").str.ljust(3, "0")
    return (parts[0].str.zfill(2) + ":" + parts[1].str.zfill(2) + ":"
            + parts[2].str.zfill(2) + "." + frac)


def load_hwinfo_csv(path: str | Path) -> pd.DataFrame:
    """Load a HWiNFO CSV (finished or still being written) per the project convention.

    Returns numeric sensor columns, a DatetimeIndex (or RangeIndex if unparsable)
    and a ``t_s`` column of elapsed seconds since the first row.
    """
    path = Path(path)
    skip = 2 if _has_footer(path) else 0
    df = pd.read_csv(path, encoding=ENCODING, skipfooter=skip, engine="python",
                     true_values=["Yes"], false_values=["No"])
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    index: pd.DatetimeIndex | None = None
    if "Date" in df.columns and "Time" in df.columns:
        try:
            index = pd.DatetimeIndex(pd.to_datetime(
                df["Date"].astype(str) + " " + _pad_time(df["Time"].astype(str)),
                dayfirst=True, format="mixed"))
        except (ValueError, TypeError):
            index = None
        df = df.drop(columns=["Date", "Time"])
    df = df.apply(pd.to_numeric, errors="coerce")
    if index is not None and len(df):
        df.index = index
        df["t_s"] = (index - index[0]).total_seconds()
    else:
        df = df.reset_index(drop=True)
        df["t_s"] = df.index.astype(float)
    return df
