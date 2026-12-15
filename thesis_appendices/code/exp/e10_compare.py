#!/usr/bin/env python3
"""E10/E10b: does holding the dead channels constant remove the RLV false alarms of E1?
E10 holds PMU 1's phase-B and phase-C channels; E10b also PMU 6's phase-A channel (dead in 2019 as well).

Compares E10 with E1 (night training hours 0-5) and E1b (six random hours) on the same seeds (0-4) and
matched densities (9k, 15k, 24k):
  1. paired differences of TPR, TNR and MCC (Wilcoxon signed-rank test over the 15 seed x density pairs);
  2. the false positive rate per test hour (06-23 UTC) for E1 and E10 with night training, from the saved
     frame scores;
  3. for every input channel of 15 March 2019, the hourly mean in standard deviations of the training
     hours (00-05 UTC), and its Spearman correlation over the test hours with the E10 false positive rate:
     which channels still drift once PMU 1's B/C channels are held.
Writes results/E10_deadch/{e10_paired.csv, e10_fpr_by_hour.csv, e10_channel_drift.csv} and the thesis
figure e10_drift.pdf.  Run:  ~/.venvs/epfl-pmu/bin/python e10_compare.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import epfl_data as ed  # noqa: E402
import make_figures as MF  # noqa: E402
from make_e1_figures import labels, TR_H, BLUE, ORANGE  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "E10_deadch")
EXP = os.environ.get("EPFL_EXPERIMENTS", "/mnt/16TB/EPFL-PMU/experiments")
SCORES = {"E1": os.path.join(EXP, "E1", "scores"), "E10": os.path.join(EXP, "E10", "chrono", "scores"),
          "E10b": os.path.join(EXP, "E10", "chrono_pmu6", "scores")}
SEEDS, NOAS = range(5), (9000, 15000, 24000)
HELD = {1: ("vb_mag", "vc_mag", "vb_ang", "vc_ang"), 6: ("va_mag", "va_ang")}
PMUS = [1, 2, 3, 4, 5, 6, 10]


def runs(path, label):
    d = pd.read_csv(path)
    d = d[(d.attack == "rlv") & (d.matched == True) & d.seed.isin(SEEDS) & d.noa_train.isin(NOAS)]  # noqa: E712
    return d.assign(run=label).set_index(["seed", "noa_train"]).sort_index()


def paired():
    pairs = [("E1", os.path.join(RES, "E1", "runs.csv"), "E10 night", os.path.join(OUT, "chrono", "runs.csv")),
             ("E1b", os.path.join(RES, "E1_randhours", "runs.csv"), "E10 random",
              os.path.join(OUT, "random", "runs.csv")),
             ("E1", os.path.join(RES, "E1", "runs.csv"), "E10b night", os.path.join(OUT, "chrono_pmu6", "runs.csv")),
             ("E10 night", os.path.join(OUT, "chrono", "runs.csv"), "E10b night",
              os.path.join(OUT, "chrono_pmu6", "runs.csv")),
             ("E1b", os.path.join(RES, "E1_randhours", "runs.csv"), "E10b random",
              os.path.join(OUT, "random_pmu6", "runs.csv"))]
    rows = []
    for bl, bp, nl, npth in pairs:
        b, n = runs(bp, bl), runs(npth, nl)
        for m in ("TPR", "TNR", "precision", "MCC"):
            dd = n[m] - b[m]
            rows.append(dict(baseline=bl, variant=nl, metric=m, baseline_mean=b[m].mean(), variant_mean=n[m].mean(),
                             fpr_reduction=(1 - (1 - n["TNR"].mean()) / (1 - b["TNR"].mean())) if m == "TNR" else np.nan,
                             diff_mean=dd.mean(), wins=int((dd > 0).sum()), n=len(dd), p=wilcoxon(dd).pvalue))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "e10_paired.csv"), index=False)
    print(out.round(4).to_string(index=False))


def fpr_by_hour():
    rows = []
    for run, sdir in SCORES.items():
        for noa in NOAS:
            for seed in SEEDS:
                f = os.path.join(sdir, f"rlv_s{seed}_tr{noa}_te{noa}.npy")
                if not os.path.exists(f):
                    print("missing", f)
                    continue
                p = np.load(f).astype(np.float32) >= 0.5
                y = labels("rlv", noa, seed)
                neg, fp = (~y).reshape(18, -1), (p & ~y).reshape(18, -1)
                for h in range(18):
                    rows.append(dict(run=run, noa=noa, seed=seed, hour=TR_H + h, fpr=fp[h].sum() / neg[h].sum()))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "e10_fpr_by_hour.csv"), index=False)
    return d


def channel_drift(fpr):
    H = 3600 * ed.FPS
    e10 = fpr[fpr.run == "E10b"].groupby("hour").fpr.mean()
    rows = []
    for p in PMUS:
        X, _, _ = ed.load_pmu_day("2019-03-15", p)
        for j, f in enumerate(ed.FEATURES):
            if f in HELD.get(p, ()):
                continue
            x = X[:, j].astype(np.float64)
            tr = x[:TR_H * H]
            sd = tr.std(ddof=1)
            if not np.isfinite(sd) or sd == 0:
                continue
            z = (x.reshape(24, H).mean(1) - tr.mean()) / sd
            zt = z[TR_H:]
            rho = spearmanr(np.abs(zt), e10.loc[TR_H:23].values).statistic
            rows.append(dict(pmu=p, channel=f, z_max_abs=np.abs(zt).max(), hour_of_max=TR_H + int(np.abs(zt).argmax()),
                             z_08=z[8], rho_with_e10b_fpr=rho))
    d = pd.DataFrame(rows).sort_values("z_max_abs", ascending=False)
    d.to_csv(os.path.join(OUT, "e10_channel_drift.csv"), index=False)
    print(d.head(15).round(2).to_string(index=False))
    return d


def figure(fpr):
    g = fpr.groupby(["run", "seed", "hour"]).fpr.mean().reset_index().groupby(["run", "hour"]).fpr.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for run, col, name in (("E1", BLUE, "E1: all channels"), ("E10", ORANGE, "E10: PMU 1 phases B, C held"),
                           ("E10b", "#1baf7a", "E10b: and PMU 6 phase A held")):
        s = g.loc[run]
        ax.plot(s.index, s["mean"] * 100, "-o", ms=3, lw=1.5, color=col, label=name)
        ax.fill_between(s.index, (s["mean"] - s["std"]).clip(lower=0) * 100, (s["mean"] + s["std"]) * 100,
                        color=col, alpha=0.18, lw=0)
    ax.axvspan(-0.5, 5.5, color="#f0efec", lw=0)
    ax.text(2.5, ax.get_ylim()[1] * 0.85, "training hours", ha="center", fontsize=7.5, color=MF.INK2)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of 15 March 2019 (UTC)")
    ax.set_ylabel("false positive rate (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    os.makedirs(MF.THESIS, exist_ok=True)
    fig.savefig(os.path.join(MF.THESIS, "e10_drift.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote e10_drift.pdf")
    day = fpr[fpr.hour.between(7, 17)].groupby("run").fpr.mean()
    night = fpr[~fpr.hour.between(7, 17)].groupby("run").fpr.mean()
    print("FPR 07-17 UTC:", (day * 100).round(1).to_dict(), " other test hours:", (night * 100).round(1).to_dict())
    print("FPR at 08 UTC:", (g.xs(8, level="hour")["mean"] * 100).round(1).to_dict())


def main():
    os.makedirs(OUT, exist_ok=True)
    paired()
    fpr = fpr_by_hour()
    figure(fpr)
    channel_drift(fpr)


if __name__ == "__main__":
    main()
