#!/usr/bin/env python3
"""Per-phase health of every PMU on every processed day: does each voltage channel measure a phase voltage?

For every day and PMU: the daily mean and SD of the three voltage magnitudes in per unit of 11,547 V,
and the median and interquartile range of the angle differences A-B and A-C. A healthy three-phase
measurement reads about 1.05 pu on every phase with A-B = +120 and A-C = -120 degrees (IQR ~0.1). A
phase that reads a few percent of nominal with wandering angles does not measure a phase voltage.
Writes results/data_quality/phase_check.csv; reads authentic data only.
  ~/.venvs/epfl-pmu/bin/python phase_check.py [--every N] [--start YYYY-MM-DD] [--out NAME.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd

import epfl_data as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "data_quality")
VBASE = 11547.0
MAG = [E.FEATURES.index(f) for f in ("va_mag", "vb_mag", "vc_mag")]
ANG = [E.FEATURES.index(f) for f in ("va_ang", "vb_ang", "vc_ang")]


def wrap_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--start", default="", help="first day (ISO); default: the first processed day")
    ap.add_argument("--out", default="phase_check.csv")
    a = ap.parse_args()
    root = os.path.join(E.PROCESSED, "pmu")
    days = [d for d in sorted(os.listdir(root)) if d >= a.start][::a.every]
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for day in days:
        pids = sorted({int(f.split("__")[0][3:]) for f in os.listdir(os.path.join(root, day)) if f.startswith("pmu")})
        for p in pids:
            try:
                x, pres, _ = E.load_pmu_day(day, p)
            except Exception as e:  # noqa: BLE001
                print(day, p, "skipped:", e, flush=True)
                continue
            x = x[pres] if pres.any() else x
            m = x[:, MAG] / VBASE
            ang = x[:, ANG].astype(np.float64)
            if np.nanmax(np.abs(ang)) < 7:  # radians
                ang = np.degrees(ang)
            ab, ac = wrap_deg(ang[:, 0] - ang[:, 1]), wrap_deg(ang[:, 0] - ang[:, 2])
            q = lambda v: (np.median(v), np.subtract(*np.percentile(v, [75, 25])))  # noqa: E731
            rows.append(dict(day=day, pmu=p, frac_present=float(pres.mean()),
                             va_pu=m[:, 0].mean(), vb_pu=m[:, 1].mean(), vc_pu=m[:, 2].mean(),
                             va_sd=m[:, 0].std(), vb_sd=m[:, 1].std(), vc_sd=m[:, 2].std(),
                             ab_med=q(ab)[0], ab_iqr=q(ab)[1], ac_med=q(ac)[0], ac_iqr=q(ac)[1]))
        print(day, "done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, a.out), index=False)


if __name__ == "__main__":
    main()
