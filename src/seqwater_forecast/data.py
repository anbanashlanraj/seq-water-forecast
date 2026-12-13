"""Load and clean the raw public datasets.

Two sources:

* Seqwater historic dam levels (daily "last observation" % full and volume, ML).
* Bureau of Meteorology (BoM) daily rainfall, product IDCJAC0009.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STORAGE_PCT_COL = "Last Observation (%)"
STORAGE_ML_COL = "Last Observation (ML)"
BOM_RAIN_COL = "Rainfall amount (millimetres)"
BOM_PERIOD_COL = "Period over which rainfall was measured (days)"


def load_storage(path: str | Path) -> pd.DataFrame:
    """Load one Seqwater historic dam-level CSV.

    Returns a daily-indexed frame with ``pct`` and ``ml`` columns. Days with no
    observation stay as NaN rows so that gaps are explicit rather than silently
    skipped.
    """
    raw = pd.read_csv(path)
    expected = {"Name", "Date", STORAGE_PCT_COL, STORAGE_ML_COL}
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    raw["Date"] = pd.to_datetime(raw["Date"], format="%d-%m-%Y")
    raw = raw.drop_duplicates(subset="Date", keep="last").set_index("Date").sort_index()

    out = pd.DataFrame(
        {
            "pct": pd.to_numeric(raw[STORAGE_PCT_COL], errors="coerce"),
            "ml": pd.to_numeric(raw[STORAGE_ML_COL], errors="coerce"),
        }
    )
    full_index = pd.date_range(out.index.min(), out.index.max(), freq="D", name="date")
    out = out.reindex(full_index)
    out.attrs["name"] = str(raw["Name"].iloc[0])
    return out


def load_storage_dir(folder: str | Path) -> dict[str, pd.DataFrame]:
    """Load every Seqwater CSV in a folder, keyed by the storage name."""
    frames = {}
    for csv in sorted(Path(folder).glob("*.csv")):
        frame = load_storage(csv)
        frames[frame.attrs["name"]] = frame
    if not frames:
        raise FileNotFoundError(f"No Seqwater CSV files found in {folder}")
    return frames


def load_bom_rainfall(path: str | Path) -> pd.DataFrame:
    """Load a BoM IDCJAC0009 daily rainfall CSV.

    Returns a daily frame with:

    * ``rain_mm``: rainfall for the 24 hours to 9 am that day. Where the observer
      recorded a multi-day accumulated total, the total is spread evenly over
      the days it covers (a standard, documented simplification).
    * ``quality``: BoM flag (Y = quality controlled, N = not yet checked).
    * ``accumulated``: True on days whose value came from spreading a total.
    """
    raw = pd.read_csv(path, dtype={"Bureau of Meteorology station number": str})
    raw["date"] = pd.to_datetime(
        dict(year=raw["Year"], month=raw["Month"], day=raw["Day"])
    )
    raw = raw.set_index("date").sort_index()

    rain = pd.to_numeric(raw[BOM_RAIN_COL], errors="coerce").astype(float)
    period = pd.to_numeric(raw[BOM_PERIOD_COL], errors="coerce")
    accumulated = pd.Series(False, index=raw.index)

    spread = rain.copy()
    multi_day = period[period > 1].index
    for end_day in multi_day:
        days = int(period.loc[end_day])
        window = pd.date_range(end=end_day, periods=days, freq="D")
        window = window[window.isin(spread.index)]
        spread.loc[window] = rain.loc[end_day] / days
        accumulated.loc[window] = True

    out = pd.DataFrame(
        {
            "rain_mm": spread,
            "quality": raw["Quality"].fillna(""),
            "accumulated": accumulated,
        }
    )
    out.attrs["station"] = str(raw["Bureau of Meteorology station number"].iloc[0])
    return out


GRID_STABLE_FROM = "2009-08-01"
CAPACITY_TOLERANCE = 0.01


def clean_grid_storage(
    grid: pd.DataFrame,
    start: str = GRID_STABLE_FROM,
    tolerance: float = CAPACITY_TOLERANCE,
) -> tuple[pd.Series, pd.DataFrame]:
    """Validate the SEQ Water Grid % series against its own volume column.

    Volume divided by % full gives the grid's implied total capacity. That figure
    is ~1.78 million ML in 2008, ~1.88 million ML in early 2009, and settles at
    ~2.20 million ML from August 2009 - i.e. the set of storages in the "grid"
    changed, so earlier percentages are not comparable. After that point, a
    record whose implied capacity is more than ``tolerance`` away from the
    stable value contradicts itself (the % and the volume cannot both be right)
    and is set to missing.

    Returns the cleaned % series and a frame describing every rejected record.
    """
    g = grid.loc[start:].copy()
    implied = g["ml"] / (g["pct"] / 100)
    capacity = float(implied.median())
    deviation = (implied / capacity - 1).abs()
    bad = deviation > tolerance

    cleaned = g["pct"].mask(bad)
    rejected = g.loc[bad, ["pct", "ml"]].assign(
        implied_capacity_ml=implied[bad].round(0),
        deviation=deviation[bad].round(4),
    )
    rejected.attrs["capacity_ml"] = capacity
    return cleaned, rejected


def last_valid(series: pd.Series) -> pd.Timestamp:
    """Date of the last non-missing value."""
    valid = series.dropna()
    if valid.empty:
        raise ValueError("series has no valid values")
    return valid.index.max()


def coverage(series: pd.Series, start: str | None = None) -> float:
    """Share of days with a value, optionally from ``start`` onwards."""
    s = series if start is None else series.loc[start:]
    return float(np.mean(s.notna())) if len(s) else 0.0
