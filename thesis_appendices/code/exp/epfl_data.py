"""Load processed EPFL PMU days (pass-1 Parquet) as aligned float32 arrays on the 20 ms grid.

A day is 86,400 s x 50 frames/s = 4,320,000 rows. Rows are placed by timestamp, not by file
order, so PMUs line up even when one of them has gaps. The thesis code concatenated per-PMU CSVs
by row index; on a day without gaps the two are identical.

Cleaning, in order:
  * frames without a valid timestamp (SOC = 0 frames, stored as INT64_MIN) are dropped;
  * duplicate timestamps keep the first occurrence (e.g. Jupyter checkpoint copies);
  * timestamps are snapped to the nearest 20 ms slot of the day window;
  * missing slots and NaN values are forward-filled (back-filled at the start of the day) and
    reported in a `present` mask, so a caller can drop or count frames with filled rows.

Day window: the day of the daily archive. Up to 31 Aug 2015 (layout A, and layout B in the B5
era) a daily archive holds the Swiss local day, which starts at local midnight (22:00 or 23:00
UTC of the previous day); layout-B hour files are named by UTC hour, but the archive groups them
by local day. From 1 Oct 2015 (layout B in the B4 era, and layout C) a daily archive holds a UTC
day. Earlier versions of this loader used the local window only up to 4 Oct 2014, so on B5 days
from 5 Oct 2014 it dropped the first one or two hours of the archive and forward-filled the last
one or two (verified for every day by the time stamps of the processed files).
"""
import datetime as dt
import glob
import os
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

PROCESSED = os.environ.get("EPFL_PROCESSED", "/mnt/16TB/EPFL-PMU/processed")
# The thesis' 9 variables per PMU, in the thesis column order.
FEATURES = ["latency", "freq", "rocof", "va_mag", "va_ang", "vb_mag", "vb_ang", "vc_mag", "vc_ang"]
FPS = 50
STEP_MS = 1000 // FPS
ROWS_PER_DAY = 86400 * FPS
INVALID_TS = np.iinfo(np.int64).min
LAYOUT_A_LAST = "2014-10-04"
LOCAL_DAY_LAST = "2015-08-31"  # last daily archive that holds a Swiss local day (see the docstring)


def day_start_ms(date):
    d = dt.date.fromisoformat(date)
    tz = ZoneInfo("Europe/Zurich") if date <= LOCAL_DAY_LAST else dt.timezone.utc
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=tz).timestamp() * 1000)


def pmu_files(date, pid):
    return sorted(glob.glob(os.path.join(PROCESSED, "pmu", date, f"pmu{pid}__*.parquet")))


def load_pmu_day(date, pid, features=FEATURES):
    """Return (X [ROWS_PER_DAY, F] float32, present [ROWS_PER_DAY] bool, info dict)."""
    files = pmu_files(date, pid)
    if not files:
        raise FileNotFoundError(f"no processed PMU{pid} file for {date}")
    t0 = day_start_ms(date)
    # Layout A 2014-10-04 switches to layout B at ~18h: both files exist and both are read.
    ts_parts, x_parts = [], []
    for f in files:
        names = set(pq.read_schema(f).names)
        miss = [c for c in features if c not in names]
        if miss:
            raise KeyError(f"{os.path.basename(f)} lacks {miss}")
        t = pq.read_table(f, columns=["ts_ms"] + list(features))
        ts_parts.append(t.column("ts_ms").to_numpy())
        x_parts.append(np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
                                        for c in features]))
    ts = np.concatenate(ts_parts)
    x = np.concatenate(x_parts)
    info = dict(date=date, pid=pid, files=[os.path.basename(f) for f in files], rows_in=int(ts.size))
    ok = ts != INVALID_TS
    info["no_timestamp"] = int((~ok).sum())
    slot = np.full(ts.shape, -1, dtype=np.int64)
    slot[ok] = np.floor_divide(ts[ok] - t0 + STEP_MS // 2, STEP_MS)
    info["off_grid"] = int((ok & ((ts - t0) % STEP_MS != 0)).sum())
    inday = ok & (slot >= 0) & (slot < ROWS_PER_DAY)
    info["outside_day"] = int((ok & ~inday).sum())
    idx = np.flatnonzero(inday)
    s = slot[idx]
    u, first = np.unique(s, return_index=True)  # first occurrence in file order
    info["duplicates"] = int(s.size - u.size)
    X = np.full((ROWS_PER_DAY, len(features)), np.nan, dtype=np.float32)
    X[u] = x[idx[first]]
    present = np.zeros(ROWS_PER_DAY, dtype=bool)
    present[u] = True
    info["missing_rows"] = int(ROWS_PER_DAY - u.size)
    nan_rows = present & np.isnan(X).any(axis=1)
    info["nan_rows"] = int(nan_rows.sum())
    present &= ~nan_rows
    _ffill_inplace(X)
    return X, present, info


def _ffill_inplace(X):
    """Forward-fill NaN per column, then back-fill leading NaN."""
    for j in range(X.shape[1]):
        col = X[:, j]
        bad = np.isnan(col)
        if not bad.any():
            continue
        if bad.all():
            col[:] = 0.0
            continue
        idx = np.where(~bad, np.arange(col.size), 0)
        np.maximum.accumulate(idx, out=idx)
        col[:] = col[idx]
        lead = np.isnan(col)
        if lead.any():
            col[lead] = col[np.flatnonzero(~lead)[0]]


def load_day(date, pids, features=FEATURES):
    """Return (X [ROWS_PER_DAY, P, F] float32, present [ROWS_PER_DAY, P] bool, infos)."""
    X = np.empty((ROWS_PER_DAY, len(pids), len(features)), dtype=np.float32)
    present = np.empty((ROWS_PER_DAY, len(pids)), dtype=bool)
    infos = []
    for k, pid in enumerate(pids):
        x, p, info = load_pmu_day(date, pid, features)
        X[:, k, :] = x
        present[:, k] = p
        infos.append(info)
        del x
    return X, present, infos


def frames(X2d, step=FPS):
    """[rows, C] -> [rows // step, step, C, 1] view-compatible reshape (rows must be a multiple)."""
    n = X2d.shape[0] // step
    return X2d[: n * step].reshape(n, step, X2d.shape[1], 1)


def frame_labels(row_labels, step=FPS):
    n = row_labels.shape[0] // step
    return row_labels[: n * step].reshape(n, step).max(axis=1)


def load_day_alvin(date, pids, features=FEATURES):
    """Rebuild a day the way the thesis CSVs were built (ConcatenatePMUdata.py):
    for each PMU, the hourly files 00h..23h in that order, each truncated to 180,000 rows, missing
    values replaced by 0, the day padded with all-zero rows to 4,320,000 rows, and the PMUs joined by
    row position (not by time stamp). Rows of an hourly file are taken from the processed data by
    their UTC hour, in time order. Returns (X [ROWS_PER_DAY, P, F], present (all True), infos)."""
    H = 3600 * FPS
    t0 = day_start_ms(date)
    X = np.zeros((ROWS_PER_DAY, len(pids), len(features)), dtype=np.float32)
    infos = []
    for k, pid in enumerate(pids):
        ts_parts, x_parts = [], []
        for f in pmu_files(date, pid):
            t = pq.read_table(f, columns=["ts_ms"] + list(features))
            ts_parts.append(t.column("ts_ms").to_numpy())
            x_parts.append(np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
                                            for c in features]))
        ts = np.concatenate(ts_parts)
        x = np.concatenate(x_parts)
        ok = ts != INVALID_TS
        ts, x = ts[ok], x[ok]
        hour = (ts - t0) // 3_600_000
        chunks, per_hour = [], []
        for h in range(24):
            sel = np.flatnonzero(hour == h)
            sel = sel[np.argsort(ts[sel], kind="stable")][:H]
            chunks.append(x[sel])
            per_hour.append(int(sel.size))
        day = np.nan_to_num(np.concatenate(chunks), nan=0.0)[:ROWS_PER_DAY]
        X[: day.shape[0], k, :] = day  # the rest stays 0 (padding)
        infos.append(dict(date=date, pid=pid, rows=int(day.shape[0]), padded_rows=int(ROWS_PER_DAY - day.shape[0]),
                          short_hours=sum(n < H for n in per_hour), prep="alvin"))
    return X, np.ones((ROWS_PER_DAY, len(pids)), bool), infos
