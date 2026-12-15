#!/usr/bin/env python3
"""E3: does a model's false-alarm rate on a test day follow how much of that day's operating point of
the compromised PMU lies outside the model's training hours? (the mechanism of E1, tested across days)

For every E3 model (training day, attack, seed and its six training hours, from training.csv) and every
other C7 test day, the share of the test day's seconds at which a voltage magnitude of PMU 1 (one-second
means of va, vb, vc) lies outside its range in the training hours (`out_any_mag`), the same for the
frequency (`out_freq`), and the 95th percentile of the largest |z| of the magnitudes against the
training hours (`zmax_mag_p95`). Correlated (Spearman) with the false-positive rate on the attacked test
day and with the alarms on the authentic test day, for the models that trained.
Reads only authentic data; writes results/E3E7E8/e3_operating_range.csv.
  ~/.venvs/epfl-pmu/bin/python e3_operating_range.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import epfl_data as E

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "E3E7E8")
PMU = 1


def main():
    d = pd.read_csv(os.path.join(RES, "crossday_runs.csv"))
    t = pd.read_csv(os.path.join(RES, "training.csv"))
    days = sorted(set(d.test_day))
    ix = [E.FEATURES.index(f) for f in ("va_mag", "vb_mag", "vc_mag", "freq")]
    X = {}
    for day in days:
        x, _, _ = E.load_pmu_day(day, PMU)
        X[day] = x[:, ix].reshape(86400, E.FPS, len(ix)).mean(1)  # one value per second
    rows = []
    for _, m in t.iterrows():
        hrs = [int(h) for h in m.train_hours.split()]
        tr = np.concatenate([X[m.train_day][h * 3600:(h + 1) * 3600] for h in hrs])
        lo, hi, mu, sd = tr.min(0), tr.max(0), tr.mean(0), tr.std(0) + 1e-12
        for day in days:
            if day == m.train_day:
                continue
            y = X[day]
            out = (y < lo) | (y > hi)
            z = np.abs((y - mu) / sd)
            rows.append(dict(train_day=m.train_day, attack=m.attack, seed=m.seed, test_day=day,
                             out_any_mag=out[:, :3].any(1).mean(), out_freq=out[:, 3].mean(),
                             zmax_mag_p95=np.percentile(z[:, :3].max(1), 95)))
    o = pd.DataFrame(rows)
    o.to_csv(os.path.join(RES, "e3_operating_range.csv"), index=False)
    s = d[d.test_type == "same attack"].merge(o, on=["train_day", "test_day", "seed"]).query("model_attack == attack")
    s = s.merge(t[["train_day", "attack", "seed", "failed"]], on=["train_day", "attack", "seed"])
    s = s[~s.failed]
    for a in ("rlv", "ma"):
        x = s[s.model_attack == a]
        for c in ("out_any_mag", "out_freq", "zmax_mag_p95"):
            print(a, c, "vs FPR", spearmanr(x[c], 1 - x.TNR), "vs alarms", spearmanr(x[c], x.alarms))
        x = x.assign(q=pd.qcut(x.out_any_mag, 4))
        print(x.groupby("q", observed=True)[["TNR", "MCC", "alarms"]].median().round(3))
    print(o.groupby("train_day").out_any_mag.mean().round(3))


if __name__ == "__main__":
    main()
