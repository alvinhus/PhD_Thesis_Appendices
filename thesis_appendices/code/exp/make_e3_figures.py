#!/usr/bin/env python3
"""E3 (other days), E7 (alarms on attack-free days) and E8 (unseen replay) in C7, from the results of
run_crossday.py only (results/E3E7E8/crossday_runs.csv and training.csv).

  e3_decay.pdf   (a) MCC of every model on every other clean day against the gap between training
                 and test day, with the weekly mean and the same-day MCC of the E1b protocol;
                 (b) RLV-CNN MCC by training day.
Writes to results/E3E7E8/:
  e3_by_gap.csv     MCC by attack and |gap| bin (models that trained)
  e3_by_day.csv     mean TPR, TNR, MCC and alarms by attack and training day / test day
  e7_summary.csv    alarms per attack-free day by attack and cause
  e8_summary.csv    replay: TPR, TNR, MCC, ROC AUC by model attack
A model whose best validation loss stayed at ln 2 (the `failed` column of training.csv) is left out
of E3 and reported separately. Needs no frame scores:  ~/.venvs/epfl-pmu/bin/python make_e3_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_figures as MF  # noqa: E402  (styles, colors, save())

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "E3E7E8")
BLUE, ORANGE = "#2a78d6", "#eb6834"      # validated order (dataviz validate_palette.js)
LIGHT = {BLUE: "#9ec5f4", ORANGE: "#f6b89c"}
COL = {"rlv": BLUE, "ma": ORANGE}
NAME = {"rlv": "RLV-CNN", "ma": "MA-CNN"}
# Same-day reference: E1b protocol at 15k, seeds 0-2, on 15, 17 and 18 March 2019 (results/E1_randhours,
# results/E2/2019-03-1{7,8}); mean over the three days.
SAME_DAY = {"rlv": np.mean([0.876, 0.815, 0.832]), "ma": np.mean([0.998, 0.997, 0.998])}
FRAMES_PER_DAY = 86400


def load():
    d = pd.read_csv(os.path.join(RES, "crossday_runs.csv"))
    t = pd.read_csv(os.path.join(RES, "training.csv"))
    bad = set(zip(t.train_day[t.failed], t.attack[t.failed], t.seed[t.failed]))
    d["failed"] = [k in bad for k in zip(d.train_day, d.model_attack, d.seed)]
    return d, t


def figure(s):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.4), gridspec_kw=dict(height_ratios=[1.35, 1]))
    for att in ("rlv", "ma"):
        x = s[s.model_attack == att]
        a.plot(x.gap_days + np.random.default_rng(0).uniform(-0.25, 0.25, len(x)), x.MCC, "o", ms=1.8, mew=0,
               color=LIGHT[COL[att]], zorder=1)
        wk = x.assign(w=np.sign(x.gap_days) * ((x.gap_days.abs() - 1) // 7 * 7 + 4)).groupby("w").MCC.mean()
        for side, lab in ((wk.index < 0, None), (wk.index > 0, f"{NAME[att]}, weekly mean")):  # no line across 0
            a.plot(wk.index[side], wk.values[side], "-o", ms=3.5, lw=1.6, color=COL[att], label=lab, zorder=3)
        a.axhline(SAME_DAY[att], ls="--", lw=1.0, color=COL[att], zorder=2)
    a.text(41, SAME_DAY["rlv"] + 0.015, "same day (E1b protocol)", ha="right", va="bottom", fontsize=7, color=MF.INK2,
           bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    a.set_xlim(-43, 43)
    a.set_ylim(0, 1.02)
    a.set_xlabel("test day minus training day (days)")
    a.set_title("(a) MCC on every other clean day", loc="left")
    a.legend(loc="lower left", ncol=1)
    r = s[s.model_attack == "rlv"]
    days = sorted(r.train_day.unique())
    for k, day in enumerate(days):
        v = r[r.train_day == day].MCC.values
        b.plot(k + np.random.default_rng(k).uniform(-0.18, 0.18, len(v)), v, "o", ms=1.8, mew=0, color=LIGHT[BLUE],
               zorder=1)
        b.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, "-", lw=2, color=BLUE, zorder=3)
    b.axhline(SAME_DAY["rlv"], ls="--", lw=1.0, color=BLUE)
    b.set_xticks(range(len(days)), [pd.Timestamp(x).strftime("%d %b") for x in days], rotation=0, fontsize=6.5)
    b.set_ylim(0, 1.02)
    b.set_xlabel("training day (2019)")
    b.set_title("(b) RLV-CNN MCC by training day", loc="left")
    fig.tight_layout(h_pad=0.8)
    MF.save(fig, "e3_decay.pdf")


def tables(d, t):
    s = d[(d.test_type == "same attack") & ~d.failed].copy()
    s["absgap"] = s.gap_days.abs()
    s["gap_bin"] = pd.cut(s.absgap, [1, 3, 7, 14, 21, 28, 43], right=False)
    g = s.groupby(["model_attack", "gap_bin"], observed=True).MCC.agg(["count", "mean", "std", "min"])
    g.to_csv(os.path.join(RES, "e3_by_gap.csv"))
    pd.concat([s.groupby(["model_attack", "train_day"])[["TPR", "TNR", "MCC", "alarms"]].mean().assign(by="train"),
               s.groupby(["model_attack", "test_day"])[["TPR", "TNR", "MCC", "alarms"]].mean().assign(by="test")]
              ).to_csv(os.path.join(RES, "e3_by_day.csv"))
    a = d[d.test_type == "same attack"]
    rows = []
    for (att, f), x in a.groupby(["model_attack", "failed"]):
        tot = x[["alarms", "alarms_filled", "alarms_transient", "alarms_spike", "alarms_none"]].sum()
        q = x.alarms.quantile([0.25, 0.5, 0.75])
        rows.append(dict(attack=att, failed=f, model_days=len(x), mean=x.alarms.mean(), q25=q[0.25], median=q[0.5],
                         q75=q[0.75], max=x.alarms.max(), pct_frames_median=100 * q[0.5] / FRAMES_PER_DAY,
                         **{f"share_{c[7:]}": 100 * tot[c] / tot.alarms for c in tot.index if c != "alarms"}))
    e7 = pd.DataFrame(rows)
    e7.to_csv(os.path.join(RES, "e7_summary.csv"), index=False)
    r = d[d.test_type == "replay"]
    e8 = r.groupby(["model_attack", "failed"])[["TPR", "TNR", "precision", "MCC", "PR_AUC", "ROC_AUC"]].agg(
        ["mean", "min", "max"])
    e8.to_csv(os.path.join(RES, "e8_summary.csv"))
    return s, g, e7, e8


def report(d, t, s, g, e7, e8):
    pd.set_option("display.width", 200)
    print("models:", len(t), "failed:", t[t.failed][["train_day", "attack", "seed", "best_val_loss"]].values.tolist())
    print(s.groupby("model_attack")[["TPR", "TNR", "precision", "MCC"]].agg(["mean", "median", "min"]).round(3).T)
    print(g.round(3))
    from scipy.stats import spearmanr
    for att in ("rlv", "ma"):
        x = s[s.model_attack == att]
        p = np.polyfit(x.absgap, x.MCC, 1)
        print(att, f"slope per 10 days {10 * p[0]:+.4f}", "Spearman |gap|", spearmanr(x.absgap, x.MCC))
        print(att, "by training day", x.groupby("train_day").MCC.mean().round(3).to_dict())
        print(att, "by test day: min", x.groupby("test_day").MCC.mean().idxmin(),
              round(x.groupby("test_day").MCC.mean().min(), 3))
    print(e7.round(2).to_string())
    print(e8.round(3).T)


def main():
    d, t = load()
    s, g, e7, e8 = tables(d, t)
    figure(s)
    report(d, t, s, g, e7, e8)


if __name__ == "__main__":
    main()
