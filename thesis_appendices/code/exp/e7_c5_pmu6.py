#!/usr/bin/env python3
"""E7 on C5: do the false alarms of the 31 Aug 2018 models follow the change of PMU 6's signal?

For every C5 test day of E7 and every hour: the mean voltage magnitudes (va, vb, vc) of PMUs 2-6, and
the share of the hour's frames that each model (RLV and MA, seeds 0-1) flags on the authentic day
(score >= 0.5, from the saved scores of run_crossday.py). Writes results/E7_C5/e7_c5_hourly.csv and
prints, per day, PMU 6's level against that of the training day and the alarm share; then the
Spearman correlation over hours between |PMU 6 level - training level| and the alarm share.
Reads authentic data and saved scores only.   ~/.venvs/epfl-pmu/bin/python e7_c5_pmu6.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import epfl_data as E

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "E7_C5")
SCORES = os.environ.get("EPFL_E7_C5_SCORES", "/mnt/16TB/EPFL-PMU/experiments/E7_C5/scores")
TRAIN = "2018-08-31"
PMUS = (2, 3, 4, 5, 6)
MAG = [E.FEATURES.index(f) for f in ("va_mag", "vb_mag", "vc_mag")]


def main():
    days = sorted({os.path.basename(f).split("__")[1][:10] for f in glob.glob(os.path.join(SCORES, "*_auth.npy"))})
    rows = []
    for day in [TRAIN] + days:
        lev = {}
        for p in PMUS:
            x, _, _ = E.load_pmu_day(day, p)
            lev[p] = x[:, MAG].mean(1).reshape(24, -1).mean(1)  # hourly mean of the three magnitudes
        al = {}
        for f in sorted(glob.glob(os.path.join(SCORES, f"{TRAIN}_*__{day}_auth.npy"))):
            tag = os.path.basename(f).split("__")[0][len(TRAIN) + 1:]
            al[tag] = (np.load(f).astype(np.float32) >= 0.5).reshape(24, -1).mean(1)
        for h in range(24):
            rows.append(dict(day=day, hour=h, **{f"pmu{p}": lev[p][h] for p in PMUS},
                             **{f"alarm_{k}": v[h] for k, v in al.items()}))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "e7_c5_hourly.csv"), index=False)
    ref = d[d.day == TRAIN][[f"pmu{p}" for p in PMUS]].mean()
    print("training-day level:", ref.round(3).to_dict())
    ac = [c for c in d.columns if c.startswith("alarm_")]
    d["alarm_rlv"] = d[[c for c in ac if "rlv" in c]].mean(1)
    d["alarm_ma"] = d[[c for c in ac if "_ma_" in c]].mean(1)
    print(d.groupby("day")[[f"pmu{p}" for p in PMUS] + ["alarm_rlv", "alarm_ma"]].mean().round(3).to_string())
    t = d[d.day != TRAIN]
    for p in PMUS:
        dev = (t[f"pmu{p}"] - ref[f"pmu{p}"]).abs()
        print(f"PMU {p}: Spearman |level - training level| vs alarm share  RLV",
              spearmanr(dev, t.alarm_rlv)[0].round(2), " MA", spearmanr(dev, t.alarm_ma)[0].round(2))
    sep = d[d.day.isin(["2018-09-01", "2018-09-02", "2018-09-03"])]
    print(sep[["day", "hour", "pmu6", "alarm_rlv", "alarm_ma"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
