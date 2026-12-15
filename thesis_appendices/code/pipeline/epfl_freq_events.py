#!/usr/bin/env python3
"""Pass 2: split frequency excursions (|f - 50 Hz| > 0.2) into causes, per hourly file.

For every PMU file that pass 1 flagged with f_absdev_max > 0.2 the processed Parquet is read
(ts_ms and freq only) and each excursion sample is classed as
  common  - at least COMMON_MIN PMUs (itself included) have an excursion within +-40 ms:
            the whole feeder saw it, so it is treated as a real network transient;
  fault   - |f - 50| > 8 Hz (the PMUs pin at 41.67 / 58.33 Hz when the estimate breaks down);
  single  - everything else (an isolated spike at one PMU).
A file is a measurement fault when >= 1 s of samples is pinned, or when more than 20 % of its rows
are single-PMU excursions; other single-PMU excursions are isolated spikes.

Writes <out>/meta/pass2/freq_events.parquet (date, unit, hour, member, counts, category) and
<out>/meta/pass2/freq_common_events.csv (one row per network transient: time, PMUs, range).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

INVALID = np.iinfo(np.int64).min
COMMON_MIN = 3
WIN_MS = 40
FAULT_HZ = 8.0
FAULT_SHARE = 0.20  # sustained faults are erratic in ~95 % of rows; PMU1 (2019) spikes in ~1 %
FAULT_MIN_PINNED = 50  # at least 1 s of pinned samples


def members(meta):
    cols = ["archive", "member", "type", "pid", "date", "hour", "t_min_ms", "t_max_ms", "f_absdev_max", "n_rows"]
    fr = []
    for f in glob.glob(os.path.join(meta, "members", "*.parquet")):
        names = pq.read_schema(f).names
        fr.append(pq.read_table(f, columns=[c for c in cols if c in names]).to_pandas())
    m = pd.concat(fr, ignore_index=True, sort=False)
    m = m[m["type"] == "pmu"].copy()
    m["pid"] = m["pid"].astype(int)
    m["hour"] = m["hour"].astype(int)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("EPFL_ROOT", "/mnt/16TB/EPFL-PMU"))
    ap.add_argument("--skip-prefix", default=None, help="testing: skip dates starting with this")
    ap.add_argument("--meta-out", default=None, help="testing: write results here instead of meta/pass2")
    a = ap.parse_args()
    meta = os.path.join(a.out, "meta")
    m = members(meta)
    flagged = m[m["f_absdev_max"].fillna(0) > 0.2]
    if a.skip_prefix:
        flagged = flagged[~flagged["date"].str.startswith(a.skip_prefix)]
    rows, events = [], []
    for date, fl in flagged.groupby("date"):
        exc = {}  # pid -> (ts, f) of excursion samples
        for pid in sorted(fl["pid"].unique()):
            ts_l, f_l = [], []
            for f in sorted(glob.glob(os.path.join(a.out, "processed", "pmu", date, f"pmu{pid}__*.parquet"))):
                t = pq.read_table(f, columns=["ts_ms", "freq"])
                ts, fr = t.column(0).to_numpy(), t.column(1).to_numpy(zero_copy_only=False).astype(np.float64)
                keep = (ts != INVALID) & np.isfinite(fr) & (np.abs(fr - 50.0) > 0.2)
                ts_l.append(ts[keep]); f_l.append(fr[keep])
            ts = np.concatenate(ts_l) if ts_l else np.zeros(0, np.int64)
            fr = np.concatenate(f_l) if f_l else np.zeros(0)
            o = np.argsort(ts, kind="stable")
            exc[pid] = (ts[o], fr[o])
        pids = list(exc)
        for pid in pids:
            ts, fr = exc[pid]
            if ts.size == 0:
                continue
            n_near = np.ones(ts.size, np.int32)
            for q in pids:
                if q == pid or exc[q][0].size == 0:
                    continue
                tq = exc[q][0]
                lo = np.searchsorted(tq, ts - WIN_MS, "left")
                hi = np.searchsorted(tq, ts + WIN_MS, "right")
                n_near += (hi > lo)
            common = n_near >= COMMON_MIN
            fault = (~common) & (np.abs(fr - 50.0) > FAULT_HZ)
            single = ~common & ~fault
            mu = m[(m["date"] == date) & (m["pid"] == pid)].dropna(subset=["t_min_ms"]).sort_values("t_min_ms")
            if mu.empty:
                continue
            k = np.clip(np.searchsorted(mu["t_min_ms"].to_numpy(), ts, "right") - 1, 0, len(mu) - 1)
            for j in np.unique(k):
                sel = k == j
                r = mu.iloc[j]
                n_rows = int(r.get("n_rows", 0) or 0)
                n_c, n_f, n_s = int((sel & common).sum()), int((sel & fault).sum()), int((sel & single).sum())
                cats = []
                if n_f >= FAULT_MIN_PINNED or (n_rows and n_s > FAULT_SHARE * n_rows):
                    cats.append("fault")
                if n_c:
                    cats.append("common")
                if n_s and "fault" not in cats:
                    cats.append("single")
                rows.append(dict(date=date, unit=f"PMU{pid}", pid=pid, hour=int(r["hour"]), member=r["member"],
                                 n_rows=n_rows, n_dev=int(sel.sum()), n_common=n_c, n_fault=n_f, n_single=n_s,
                                 f_min=float(fr[sel].min()), f_max=float(fr[sel].max()), category="+".join(cats)))
        # network transients: cluster common excursion samples of all PMUs within 1 s
        allc = []
        for pid in pids:
            ts, fr = exc[pid]
            if ts.size:
                allc.append(pd.DataFrame(dict(ts=ts, f=fr, pid=pid)))
        if allc:
            d = pd.concat(allc).sort_values("ts")
            d = d[d.groupby((d["ts"].diff() > 1000).cumsum())["pid"].transform("nunique") >= COMMON_MIN]
            for _, g in d.groupby((d["ts"].diff() > 1000).cumsum()):
                if g["pid"].nunique() >= COMMON_MIN and (np.abs(g["f"] - 50) <= FAULT_HZ).all():
                    events.append(dict(date=date, start_utc=pd.to_datetime(g["ts"].min(), unit="ms"),
                                       duration_ms=int(g["ts"].max() - g["ts"].min()),
                                       pmus=",".join(map(str, sorted(g["pid"].unique()))),
                                       f_min=round(float(g["f"].min()), 3), f_max=round(float(g["f"].max()), 3),
                                       samples=len(g)))
    od = a.meta_out or os.path.join(meta, "pass2")
    os.makedirs(od, exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(od, "freq_events.parquet"), index=False)
    pd.DataFrame(events).to_csv(os.path.join(od, "freq_common_events.csv"), index=False)
    print(f"frequency events: {len(rows)} files, {len(events)} network transients")


if __name__ == "__main__":
    main()
