#!/usr/bin/env python3
"""Offsets between the voltage measurements of the PMUs of the EPFL feeder.

The true nodal voltages of the feeder differ by less than 0.01 % (series impedance about 0.1 ohm,
a few amperes at the head). This script measures how much the *measured* voltages differ: for one
day per month (the 15th, or the first day of the month in the archive), for each phase, it takes
the PMUs whose channel measures the medium voltage (daily median within 0.9--1.1 pu of 20 kV/sqrt(3);
this leaves out dead channels, faulted days and PMU 10) and reports
  * the magnitude offset of each PMU from the median of the PMUs (median over the day, in %),
    and their spread (max - min);
  * the stability of these ratios: the interquartile range over the day of each PMU's ratio to
    the median of the PMUs (in %);
  * the angle offset of each PMU from the first valid PMU (median of the wrapped difference, mrad).
Writes results/data_quality/voltage_offsets.csv and prints a summary per configuration.

  KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python voltage_offsets.py
"""
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from epfl_data import PROCESSED, load_pmu_day  # noqa: E402

VNOM = 20000 / np.sqrt(3)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "data_quality",
                   "voltage_offsets.csv")


def config(date):
    # B5 spans file layouts A and B (Aug 2014 - Aug 2015); see the thesis, configurations
    if date <= "2015-08-31":
        return "B5"
    if date <= "2016-12-31":
        return "B4"
    if date <= "2018-12-31":
        return "C5"
    return "C7"


def days():
    all_days = sorted(os.path.basename(d) for d in glob.glob(os.path.join(PROCESSED, "pmu", "20*")))
    picked = {}
    for d in all_days:
        ym = d[:7]
        if ym not in picked or d[8:] == "15":
            if ym not in picked or picked[ym][8:] != "15":
                picked[ym] = d
    return sorted(picked.values())


def pmus(date):
    files = glob.glob(os.path.join(PROCESSED, "pmu", date, "pmu*__*.parquet"))
    return sorted({int(os.path.basename(f)[3:].split("__")[0]) for f in files})


def main():
    rows = []
    for date in days():
        data = {}
        for p in pmus(date):
            try:
                X, present, _ = load_pmu_day(date, p, ["va_mag", "vb_mag", "vc_mag", "va_ang", "vb_ang", "vc_ang"])
            except Exception as e:  # noqa: BLE001
                print(date, p, "skipped:", e)
                continue
            X[~present] = np.nan  # use measured rows only
            data[p] = X
        for k, ph in enumerate("abc"):
            ok = [p for p in data if 0.9 < np.nanmedian(data[p][:, k]) / VNOM < 1.1]
            if len(ok) < 2:
                continue
            M = np.column_stack([data[p][:, k] for p in ok])
            ref = np.nanmedian(M, axis=1)
            ref_ang = data[ok[0]][:, 3 + k]
            for j, p in enumerate(ok):
                r = M[:, j] / ref - 1
                q75, q25 = np.nanpercentile(r, [75, 25])
                dang = np.angle(np.exp(1j * (data[p][:, 3 + k] - ref_ang)))
                rows.append(dict(date=date, config=config(date), phase=ph, pmu=p,
                                 median_V=round(float(np.nanmedian(M[:, j])), 1),
                                 offset_pct=round(100 * float(np.nanmedian(r)), 4),
                                 ratio_iqr_pct=round(100 * float(q75 - q25), 5),
                                 angle_offset_mrad=round(1e3 * float(np.nanmedian(dang)), 3),
                                 ref_pmu_angle=ok[0]))
        print(date, "done", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary
    print("\nconfig  days  magnitude spread per day and phase (%)  max ratio IQR (%)  max |angle offset| (mrad)")
    for c in ["B5", "B4", "C5", "C7"]:
        sel = [r for r in rows if r["config"] == c]
        if not sel:
            continue
        spreads, iqrs, angs = [], [], []
        for d in sorted({r["date"] for r in sel}):
            for ph in "abc":
                g = [r for r in sel if r["date"] == d and r["phase"] == ph]
                if len(g) >= 2:
                    o = [r["offset_pct"] for r in g]
                    spreads.append(max(o) - min(o))
        iqrs = [r["ratio_iqr_pct"] for r in sel]
        angs = [abs(r["angle_offset_mrad"]) for r in sel]
        print(f"{c:6s} {len({r['date'] for r in sel}):5d}  {min(spreads):.2f}-{max(spreads):.2f}"
              f"{'':28s}{max(iqrs):.4f}{'':12s}{max(angs):.1f}")
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
