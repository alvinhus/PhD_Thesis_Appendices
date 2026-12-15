#!/usr/bin/env python3
"""E1b (random training hours) against E1 (hours 0-6) and the thesis, from runs.csv only.

  e1b_hours.pdf   RLV matched densities: TNR and TPR of the thesis single runs, E1 and E1b
                  (mean +- SD over ten seeds, and every seed)
Writes to results/E1_randhours/:
  e1b_matched.csv   matched-density metrics of E1 and E1b, both attacks
  e1b_per_seed.csv  per seed: training hours, RLV TNR/TPR (mean over matched densities)
and to <thesis>/chapters/archive/generated/ the table rows e1b_rlv_rows.tex,
e1b_metrics_rows.tex and e1b_seed_rows.tex (pasted into 08_results.tex, because \\input
breaks inside tabular).
Needs no frame scores, so it runs on any machine:  /usr/bin/python3 -I make_e1b_figures.py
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
from summarize_e1 import THESIS  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES_E1 = os.path.join(ROOT, "results", "E1")
RES_B = os.path.join(ROOT, "results", "E1_randhours")
THESIS_GEN = os.path.abspath(os.path.join(ROOT, "..", "LatestUpdatedPHDNovember", "Source", "chapters", "archive",
                                          "generated"))
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"   # validated order (dataviz validate_palette.js)
LIGHT = {BLUE: "#9ec5f4", GREEN: "#9fdcc4"}
# Hourly mean of PMU 1's phase-B voltage magnitude in SD of hours 0-6 (thesis tab:arch-drift,
# computed by make_e1_figures.py drift() on the desktop). Hours 00-05 lie below 2.4.
Z_VB = {6: 2.4, 7: 5.8, 8: 9.1, 9: 10.4, 10: 10.3, 11: 9.3, 12: 5.1, 13: 3.7, 14: 6.3, 15: 7.2, 16: 6.1,
        17: 5.6, 18: 6.0, 19: 3.5, 20: 1.0, 21: 0.3, 22: 0.0, 23: -0.3}
PEAK = (8, 9, 10, 11)  # the four hours with z >= 9.1
FAILED_LOSS = 0.68     # best validation loss of a run that never left the constant prediction (ln 2)


def load():
    out = {}
    for name, res in (("E1", RES_E1), ("E1b", RES_B)):
        r = pd.read_csv(os.path.join(res, "runs.csv"))
        for m in ("TPR", "TNR", "FPR", "precision", "F1", "PR_AUC"):
            r[m] = 100 * r[m]
        out[name] = r
    return out


def matched(runs):
    rows = []
    for name, r in runs.items():
        m = r[r.matched]
        for (att, noa), s in m.groupby(["attack", "noa_train"]):
            ok = s[s.best_val_loss < FAILED_LOSS]
            rows.append(dict(exp=name, attack=att, noa=noa, n=len(s), failed=len(s) - len(ok),
                             **{f"{k}_mean": s[k].mean() for k in ("TPR", "TNR", "precision", "F1", "MCC", "PR_AUC")},
                             **{f"{k}_sd": s[k].std(ddof=1) for k in ("TPR", "TNR", "precision", "F1", "MCC")},
                             TPR_trained=ok.TPR.mean()))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES_B, "e1b_matched.csv"), index=False)
    return d


def per_seed(b):
    s = b[(b.attack == "rlv") & b.matched].groupby(["seed", "train_hours"])[["TNR", "TPR", "MCC"]].mean().reset_index()
    hrs = s.train_hours.str.split().apply(lambda h: [int(x) for x in h])
    s["peak_hours"] = hrs.apply(lambda h: " ".join(f"{x:02d}" for x in h if x in PEAK))
    s["max_z"] = hrs.apply(lambda h: max(Z_VB.get(x, -np.inf) for x in h))
    s.to_csv(os.path.join(RES_B, "e1b_per_seed.csv"), index=False)
    return s


def figure(runs):
    dens = [9000, 12000, 15000, 18000, 21000, 24000]
    x = np.arange(len(dens))
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
    for ax, m, i in ((axes[0], "TNR", 1), (axes[1], "TPR", 0)):
        for name, col, mk, off in (("E1", BLUE, "o", -0.17), ("E1b", GREEN, "s", 0.17)):
            r = runs[name]
            mu, sd = [], []
            for k, d in enumerate(dens):
                v = r[(r.attack == "rlv") & (r.noa_train == d) & (r.noa_test == d)][m]
                mu.append(v.mean()); sd.append(v.std(ddof=1))
                ax.plot(k + off + np.linspace(-0.07, 0.07, len(v)), v.values, mk, ms=2.2, mew=0, color=LIGHT[col],
                        zorder=1)
            lab = ("E1: hours 00–06 UTC" if name == "E1" else "E1b: random 6 h") + " (mean ± SD)"
            ax.errorbar(x + off, mu, yerr=sd, fmt=mk, ms=4, color=col, ecolor=col, elinewidth=1.2, capsize=2.2,
                        label=lab, zorder=3)
        th = [THESIS.get(("rlv", d, d), (np.nan, np.nan))[i] for d in dens]
        ax.plot(x, th, "D", ms=4.5, mfc="none", mec=ORANGE, mew=1.3, label="thesis, single run", zorder=4)
        ax.set_title(f"RLV-CNN {m} (%), matched densities", loc="left")
    axes[0].set_ylim(48, 101)
    axes[1].set_ylim(76, 99)
    axes[1].set_xticks(x, [f"{d // 1000}k" for d in dens])
    axes[1].set_xlabel("attacked rows per hour (train = test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=1, loc="upper center", bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout(h_pad=0.6)
    MF.save(fig, "e1b_hours.pdf")


def tex_rows(runs, mt, seeds):
    os.makedirs(THESIS_GEN, exist_ok=True)
    e1, b = runs["E1"], runs["E1b"]
    rl = []
    for (att, tr, te), (t_tpr, t_tnr) in THESIS.items():
        if att != "rlv":
            continue
        cells = [f"{tr // 1000}k/{te // 1000}k"]
        for m, t in (("TPR", t_tpr), ("TNR", t_tnr)):
            a = e1[(e1.attack == att) & (e1.noa_train == tr) & (e1.noa_test == te)][m]
            v = b[(b.attack == att) & (b.noa_train == tr) & (b.noa_test == te)][m]
            z = (t - v.mean()) / v.std(ddof=1)
            cells += [f"{t:.2f}", f"{a.mean():.1f}", f"${v.mean():.1f} \\pm {v.std(ddof=1):.1f}$", f"${z:+.1f}$"]
        rl.append(" & ".join(cells) + r" \\")
    mr = []
    for att in ("rlv", "ma"):
        for _, p in mt[(mt.exp == "E1b") & (mt.attack == att)].sort_values("noa").iterrows():
            q = mt[(mt.exp == "E1") & (mt.attack == att) & (mt.noa == p.noa)].iloc[0]
            mr.append(f"{att.upper():<3} & {p.noa // 1000:>2}{{,}}000 & {p.failed} & {p.TPR_mean:.2f} & {p.TNR_mean:.2f} & "
                      f"{p.precision_mean:.2f} & {p.F1_mean:.2f} & {p.MCC_mean:.2f} & {q.MCC_mean:.2f} \\\\")
        if att == "rlv":
            mr.append(r"\midrule")
    sr = []
    for _, s in seeds.iterrows():
        hrs = " ".join(f"{int(h):02d}" for h in s.train_hours.split())
        sr.append(f"{s.seed} & \\texttt{{{hrs}}} & {s.peak_hours or '--'} & {s.max_z:.1f} & {s.TNR:.1f} & {s.TPR:.1f} \\\\")
    for name, rows in (("e1b_rlv_rows.tex", rl), ("e1b_metrics_rows.tex", mr), ("e1b_seed_rows.tex", sr)):
        with open(os.path.join(THESIS_GEN, name), "w") as fh:
            fh.write("% generated by IEEE access 2027/code/exp/make_e1b_figures.py\n" + "\n".join(rows) + "\n")
        print("wrote", name)


def report(runs, mt, seeds):
    b = runs["E1b"]
    print(mt.round(2).to_string())
    print(seeds.round(2).to_string())
    m = b.drop_duplicates(["attack", "seed", "noa_train"])
    print("failed models:", m[m.best_val_loss >= FAILED_LOSS][["attack", "seed", "noa_train", "best_val_loss",
                                                                   "epochs_run", "best_epoch"]].values.tolist())
    rv = b[b.attack == "rlv"]
    spread = rv.groupby(["seed", "noa_train"]).agg(tpr=("TPR", lambda v: v.max() - v.min()),
                                                   tnr=("TNR", lambda v: v.max() - v.min()))
    print(f"RLV, per model across test densities: TPR spread max {spread.tpr.max():.2f}, TNR spread max "
          f"{spread.tnr.max():.3f} points")
    print(f"RLV TNR over all seeds and matched densities: {rv[rv.matched].TNR.min():.1f}-{rv[rv.matched].TNR.max():.1f}")
    print("training time per model (s):", m.groupby("attack").train_s.mean().round(1).to_dict(),
          "epochs:", m.groupby("attack").epochs_run.mean().round(1).to_dict(),
          "grad accumulation used:", int((m.grad_accum > 1).sum()))


def main():
    runs = load()
    mt = matched(runs)
    seeds = per_seed(runs["E1b"])
    figure(runs)
    tex_rows(runs, mt, seeds)
    report(runs, mt, seeds)


if __name__ == "__main__":
    main()
