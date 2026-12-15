#!/usr/bin/env python3
"""E1 figures and tables for the thesis chapter and the paper (run after E1 finishes).

  e1_reproduction.pdf  thesis single runs vs ten-seed mean +- SD (TPR, TNR; RLV, MA)
  e1_grid.pdf          heat maps of mean TNR/F1 (RLV) and TPR/F1 (MA) over train x test NOA
  e1_drift.pdf         per-hour false positive rate (mean +- SD over seeds, matched densities)
                       and the hourly mean of PMU 1's phase-B voltage in training SD
Also writes the table rows for the thesis (chapters/archive/generated/e1_rows.tex) and
per-hour numbers (results/E1/e1_fpr_by_hour.csv).
Run: /usr/bin/python3 -I make_e1_figures.py [--res results/E1]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks as A  # noqa: E402
import make_figures as MF  # noqa: E402  (styles, colors, save())
from summarize_e1 import THESIS  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
THESIS_GEN = os.path.abspath(os.path.join(ROOT, "..", "LatestUpdatedPHDNovember", "Source", "chapters", "archive",
                                          "generated"))
SCORES = os.environ.get("EPFL_E1_SCORES", "/mnt/16TB/EPFL-PMU/experiments/E1/scores")
TR_H = 6
BLUE, ORANGE = "#2a78d6", "#eb6834"


def labels(kind, noa, seed):
    R = 24 * A.HOUR_ROWS
    if kind == "rlv":
        ev = A.place_runs(R, noa, 50, 50, A.seed_for(seed, "rlv", noa, "attack"))
        lab = np.zeros(R, np.uint8)
        for s, L in ev:
            lab[s:s + L] = 1
    else:
        _, lab, _ = A.mirror(np.zeros((R, 1), np.float32), noa, A.seed_for(seed, "ma", noa, "attack"))
    return lab[TR_H * A.HOUR_ROWS:].reshape(-1, 50).max(1).astype(bool)


def reproduction(r, res):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), gridspec_kw=dict(width_ratios=[9, 7]))
    for j, att in enumerate(["rlv", "ma"]):
        pairs = [k for k in THESIS if k[0] == att]
        x = np.arange(len(pairs))
        for i, m in enumerate(["TPR", "TNR"]):
            ax = axes[i, j]
            mu, sd, th = [], [], []
            for k, (a, tr, te) in enumerate(pairs):
                s = r[(r.attack == a) & (r.noa_train == tr) & (r.noa_test == te)][m] * 100
                mu.append(s.mean()); sd.append(s.std(ddof=1)); th.append(THESIS[(a, tr, te)][i])
                jit = np.linspace(-0.18, 0.18, len(s)) if len(s) > 1 else np.zeros(1)
                ax.plot(k + jit, s.values, "o", ms=2.4, mew=0, color="#9ec5f4", zorder=1,
                        label="individual seeds" if k == 0 else None)
            ax.errorbar(x, mu, yerr=sd, fmt="o", ms=4, color=BLUE, ecolor=BLUE, elinewidth=1.2, capsize=2.5,
                        label="this work, 10 seeds (mean ± SD)")
            ax.plot(x, th, "D", ms=4.5, mfc="none", mec=ORANGE, mew=1.3, label="thesis, single run")
            ax.set_xticks(x, [f"{tr // 1000}k→{te // 1000}k" for (_, tr, te) in pairs], rotation=45, ha="right")
            ax.set_title(f"{att.upper()} {m} (%)", loc="left")
            vals = r[r.attack == att][m] * 100
            lo = min(min(np.array(mu) - np.nan_to_num(sd)), min(th), vals[vals > 50].min() if (vals > 50).any() else 0)
            if (vals < 50).any():  # a failed run: show the full range so it stays visible
                lo = -2
            ax.set_ylim(max(-2, lo - 3), 100.8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    MF.save(fig, "e1_reproduction.pdf")


def grid(r):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", MF.SEQ[1:])
    panels = [("rlv", "TNR"), ("rlv", "F1"), ("ma", "TPR"), ("ma", "F1")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), gridspec_kw=dict(width_ratios=[6, 6, 5, 5]))
    for ax, (att, m) in zip(axes, panels):
        s = r[r.attack == att]
        t = s.pivot_table(index="noa_train", columns="noa_test", values=m, aggfunc="mean") * 100
        im = ax.imshow(t.values, cmap=cmap, vmin=max(0, np.floor(t.values.min() / 10) * 10), vmax=100)
        ax.grid(False)
        ax.set_xticks(range(len(t.columns)), [f"{c // 1000}" for c in t.columns])
        ax.set_yticks(range(len(t.index)), [f"{c // 1000}" for c in t.index])
        ax.set_xlabel("test NOA (k)")
        if ax is axes[0] or ax is axes[2]:
            ax.set_ylabel("train NOA (k)")
        for (yy, xx), v in np.ndenumerate(t.values):
            ax.text(xx, yy, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if v > (t.values.min() + 100) / 2 else MF.INK)
        ax.set_title(f"{att.upper()} {m} (%)", loc="left")
    fig.tight_layout(w_pad=0.6)
    MF.save(fig, "e1_grid.pdf")


def drift(r, res):
    rows = []
    for att, grid_ in (("rlv", [9000, 12000, 15000, 18000, 21000, 24000]), ("ma", [9000, 15000, 18000, 21000, 24000])):
        for noa in grid_:
            for seed in sorted(r.seed.unique()):
                f = os.path.join(SCORES, f"{att}_s{seed}_tr{noa}_te{noa}.npy")
                if not os.path.exists(f):
                    continue
                sc = np.load(f).astype(np.float32)
                y = labels(att, noa, seed)
                p = sc >= 0.5
                neg = (~y).reshape(18, -1)
                fp = (p & ~y).reshape(18, -1)
                for h in range(18):
                    rows.append(dict(attack=att, noa=noa, seed=seed, hour=6 + h, fpr=fp[h].sum() / neg[h].sum()))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(res, "e1_fpr_by_hour.csv"), index=False)
    per_seed = d.groupby(["attack", "seed", "hour"]).fpr.mean().reset_index()  # mean over densities
    agg = per_seed.groupby(["attack", "hour"]).fpr.agg(["mean", "std"]).reset_index()
    # PMU 1 phase-B voltage magnitude, hourly mean in training-hour SD
    import epfl_data as ed
    X, _, _ = ed.load_pmu_day("2019-03-15", 1)
    H = A.HOUR_ROWS
    j = ed.FEATURES.index("vb_mag")
    tr = X[:TR_H * H, j].astype(np.float64)
    z = (X[:, j].reshape(24, H).astype(np.float64).mean(1) - tr.mean()) / tr.std(ddof=1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for att, col, name in (("rlv", BLUE, "RLV-CNN"), ("ma", ORANGE, "MA-CNN")):
        g = agg[agg.attack == att]
        a1.plot(g.hour, g["mean"] * 100, "-o", ms=3, lw=1.5, color=col, label=name)
        a1.fill_between(g.hour, (g["mean"] - g["std"]).clip(lower=0) * 100, (g["mean"] + g["std"]) * 100,
                        color=col, alpha=0.18, lw=0)
        a1.text(23.4, g["mean"].iloc[-1] * 100 + (5 if att == "rlv" else -5), name, va="center", fontsize=7.5,
                color=MF.INK)
    a1.set_ylabel("false positive rate (%)")
    a1.set_title("False alarms per test hour (mean ± SD over seeds, matched densities)", loc="left")
    a1.axvspan(-0.5, 5.5, color="#f0efec", lw=0)
    a2.bar(range(24), z, color=MF.PMU_COLOR[1], width=0.8)
    a2.axhline(0, color=MF.INK2, lw=0.6)
    a2.set_ylabel("$z$ (training SD)")
    a2.set_title("PMU 1 phase-B voltage magnitude, hourly mean", loc="left")
    a2.axvspan(-0.5, 5.5, color="#f0efec", lw=0, zorder=0)
    a2.text(2.5, max(z) * 0.85, "training hours", ha="center", fontsize=7.5, color=MF.INK2)
    a2.set_xlabel("hour of 15 March 2019 (UTC)")
    a2.set_xticks(range(0, 24, 2))
    a1.set_xlim(-0.5, 24.5)
    fig.tight_layout()
    MF.save(fig, "e1_drift.pdf")
    return agg


def table_rows(r):
    os.makedirs(THESIS_GEN, exist_ok=True)
    out = []
    for (att, tr, te), (t_tpr, t_tnr) in THESIS.items():
        s = r[(r.attack == att) & (r.noa_train == tr) & (r.noa_test == te)]
        if s.empty:
            continue
        cells = [att.upper(), f"{tr // 1000}k/{te // 1000}k"]
        for m, t in (("TPR", t_tpr), ("TNR", t_tnr)):
            v = s[m] * 100
            mu, sd = v.mean(), v.std(ddof=1)
            z = (t - mu) / sd if sd > 0 else float("nan")
            cells += [f"{t:.2f}", f"${mu:.2f} \\pm {sd:.2f}$", f"${z:+.1f}$"]
        out.append(" & ".join(cells) + r" \\")
    with open(os.path.join(THESIS_GEN, "e1_rows.tex"), "w") as fh:
        fh.write("% generated by IEEE access 2027/code/exp/make_e1_figures.py\n" + "\n".join(out) + "\n")
    print("wrote", os.path.join(THESIS_GEN, "e1_rows.tex"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E1"))
    a = ap.parse_args()
    r = pd.read_csv(os.path.join(a.res, "runs.csv"))
    reproduction(r, a.res)
    grid(r)
    agg = drift(r, a.res)
    table_rows(r)
    print(agg.pivot(index="hour", columns="attack", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
