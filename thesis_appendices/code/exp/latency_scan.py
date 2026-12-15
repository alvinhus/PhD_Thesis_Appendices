#!/usr/bin/env python3
"""Latency drift: daily median reporting latency of every day of the archive, and hourly latency per PMU
around the one drift found (1-4 March 2016, all PMUs of B4 at once).

The daily medians come from the inventory (data_inventory/day_summary.csv, column lat_p50, written by
pipeline/epfl_report.py). A day is flagged when its median differs from the median of its configuration
by more than --tol ms. For the flagged period, the hourly median latency of every PMU is read from the
processed data. Reads authentic data only.
  ~/.venvs/epfl-pmu/bin/python latency_scan.py [--tol 5] [--days 2016-02-29,...]
Writes results/data_quality/latency_daily.csv and latency_hourly_2016-03.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

import epfl_data as E

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(ROOT, "results", "data_quality")
DAYS = "2016-02-29,2016-03-01,2016-03-02,2016-03-03,2016-03-04,2016-03-05"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=5.0, help="flag days this many ms from the configuration median")
    ap.add_argument("--days", default=DAYS, help="days for the hourly table (comma-separated)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    d = pd.read_csv(os.path.join(ROOT, "data_inventory", "day_summary.csv"))
    d["lat_ms"] = d["lat_p50"] * 1000.0
    d["config_median_ms"] = d.groupby("config")["lat_ms"].transform("median")
    d["dev_ms"] = d["lat_ms"] - d["config_median_ms"]
    d["flag"] = d["dev_ms"].abs() > a.tol
    d[["date", "config", "lat_ms", "config_median_ms", "dev_ms", "flag"]].to_csv(
        os.path.join(OUT, "latency_daily.csv"), index=False)
    print("flagged days:\n", d.loc[d.flag, ["date", "config", "lat_ms", "dev_ms"]].to_string(index=False))
    print("largest deviation per configuration outside the flagged days (ms):")
    print(d[~d.flag].assign(a=lambda x: x.dev_ms.abs()).groupby("config")["a"].max().round(2).to_string())

    rows = []
    for day in a.days.split(","):
        pdir = os.path.join(E.PROCESSED, "pmu", day)
        if not os.path.isdir(pdir):
            continue
        pids = sorted({int(f.split("__")[0][3:]) for f in os.listdir(pdir) if f.startswith("pmu")})
        for p in pids:
            x, pres, _ = E.load_pmu_day(day, p, features=["latency"])
            lat = x[:, 0].astype(np.float64).reshape(24, -1) * 1000.0
            ok = pres.reshape(24, -1)
            for h in range(24):
                v = lat[h][ok[h]]
                rows.append(dict(day=day, pmu=p, hour_utc=h, present=float(ok[h].mean()),
                                 lat_median_ms=float(np.median(v)) if v.size else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "latency_hourly_2016-03.csv"), index=False)
    if len(out):
        print(out.pivot_table(index=["day", "hour_utc"], columns="pmu", values="lat_median_ms").round(0).to_string())


if __name__ == "__main__":
    main()
