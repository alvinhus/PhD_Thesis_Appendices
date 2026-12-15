#!/usr/bin/env python3
"""Summarise E1 (results/E1/runs.csv) against the thesis / Telfor 2025 numbers.

Writes <res>/E1_SUMMARY.md, <res>/e1_thesis_pairs.csv, <res>/e1_grid.csv
and <res>/e1_table.tex (a table body to paste into the single-file paper).
Run: /usr/bin/python3 -I summarize_e1.py [--res results/E1_randhours --label E1b]
Plan v2 go/no-go: E1 reproduces when the thesis value is within about 2 SD of our seed mean.
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", "E1"))

# Telfor 2025 / thesis chapter 4 tables (single runs, %): (attack, NOA train, NOA test): TPR, TNR
THESIS = {
    ("rlv", 9000, 9000): (92.11, 90.91), ("rlv", 12000, 12000): (92.05, 97.84),
    ("rlv", 15000, 15000): (93.72, 97.60), ("rlv", 18000, 18000): (94.70, 95.53),
    ("rlv", 21000, 9000): (91.29, 97.29), ("rlv", 24000, 24000): (92.82, 97.57),
    ("rlv", 9000, 21000): (88.91, 97.12), ("rlv", 24000, 9000): (89.63, 99.48),
    ("rlv", 9000, 24000): (91.32, 94.77),
    ("ma", 9000, 9000): (99.86, 99.36), ("ma", 15000, 15000): (96.86, 99.53),
    ("ma", 18000, 18000): (94.41, 99.88), ("ma", 21000, 21000): (99.38, 99.90),
    ("ma", 24000, 24000): (87.98, 99.92), ("ma", 24000, 9000): (99.71, 99.86),
    ("ma", 24000, 15000): (99.49, 99.85),
}
MET = ["TPR", "TNR", "precision", "F1", "MCC", "PR_AUC"]


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES, help="results folder with runs.csv (default results/E1)")
    ap.add_argument("--label", default="E1", help="experiment name for the summary heading")
    a = ap.parse_args()
    RES = os.path.abspath(a.res)
    r = pd.read_csv(os.path.join(RES, "runs.csv"))
    for m in ("TPR", "TNR", "FPR", "FNR", "precision", "F1", "PR_AUC"):
        r[m] = 100 * r[m]
    g = r.groupby(["attack", "noa_train", "noa_test"])
    grid = g[MET + ["prevalence", "epochs_run"]].agg(["mean", "std"]).reset_index()
    grid.columns = ["_".join(c).strip("_") for c in grid.columns]
    grid["n_seeds"] = g.size().values
    grid.to_csv(os.path.join(RES, "e1_grid.csv"), index=False)

    rows = []
    for (att, tr, te), (t_tpr, t_tnr) in THESIS.items():
        s = r[(r.attack == att) & (r.noa_train == tr) & (r.noa_test == te)]
        if s.empty:
            continue
        row = dict(attack=att.upper(), train=tr, test=te, n=len(s), thesis_TPR=t_tpr, thesis_TNR=t_tnr)
        for m, t in (("TPR", t_tpr), ("TNR", t_tnr)):
            mu, sd = s[m].mean(), s[m].std(ddof=1)
            row[f"{m}_mean"], row[f"{m}_sd"] = mu, sd
            row[f"{m}_min"], row[f"{m}_max"] = s[m].min(), s[m].max()
            row[f"{m}_z"] = (t - mu) / sd if sd > 0 else np.nan
        row["F1_mean"], row["MCC_mean"], row["PR_AUC_mean"] = s["F1"].mean(), s["MCC"].mean(), s["PR_AUC"].mean()
        row["within_2sd"] = bool(abs(row["TPR_z"]) <= 2 and abs(row["TNR_z"]) <= 2)
        rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs.to_csv(os.path.join(RES, "e1_thesis_pairs.csv"), index=False)

    def pm(mu, sd):
        return f"{mu:.2f} ± {sd:.2f}"

    hrs = (f" Training hours per seed: " + "; ".join(f"seed {k}: {v}" for k, v in
           r.drop_duplicates("seed").set_index("seed").train_hours.items()) + ".") if "train_hours" in r else ""
    L = [f"# {a.label}: reproduction of the thesis results on 15 March 2019\n",
         f"{r.seed.nunique()} seeds ({', '.join(map(str, sorted(r.seed.unique())))}), "
         f"{len(r.groupby(['attack', 'seed', 'noa_train']))} trained models, {len(r)} model-test evaluations. "
         "Values in %, mean ± SD over seeds; thesis values are single runs. "
         "z = (thesis − mean) / SD; |z| ≤ 2 counts as reproduced (Plan v2)." + hrs + "\n",
         "## Thesis pairs\n",
         "| attack | train → test | n | TPR thesis | TPR ours | z | TNR thesis | TNR ours | z | F1 ours | MCC ours | within 2 SD |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, p in pairs.iterrows():
        L.append(f"| {p.attack} | {p.train:,} → {p.test:,} | {p.n} | {p.thesis_TPR:.2f} | {pm(p.TPR_mean, p.TPR_sd)} | "
                 f"{p.TPR_z:+.1f} | {p.thesis_TNR:.2f} | {pm(p.TNR_mean, p.TNR_sd)} | {p.TNR_z:+.1f} | "
                 f"{p.F1_mean:.1f} | {p.MCC_mean:.3f} | {'yes' if p.within_2sd else '**no**'} |")
    L.append(f"\nReproduced within 2 SD: {int(pairs.within_2sd.sum())} of {len(pairs)} thesis pairs.\n")
    for att in sorted(r.attack.unique()):
        s = r[r.attack == att]
        for m in ("TPR", "TNR", "F1", "MCC"):
            t = s.pivot_table(index="noa_train", columns="noa_test", values=m, aggfunc="mean")
            sd = s.pivot_table(index="noa_train", columns="noa_test", values=m, aggfunc="std")
            L.append(f"\n## {att.upper()} {m}: train NOA (rows) × test NOA (columns), mean ± SD\n")
            L.append("| train \\ test | " + " | ".join(f"{c:,}" for c in t.columns) + " |")
            L.append("|---|" + "---|" * len(t.columns))
            f = "{:.3f}" if m == "MCC" else "{:.2f}"
            for i in t.index:
                L.append(f"| {i:,} | " + " | ".join(f"{f.format(t.loc[i, c])} ± {f.format(sd.loc[i, c])}"
                                                   for c in t.columns) + " |")
    ep = r.drop_duplicates(["attack", "seed", "noa_train"]).groupby("attack")[["epochs_run", "best_epoch", "train_s"]].mean()
    L.append("\n## Training\n\n" + "\n".join(f"- {a.upper()}: {v.epochs_run:.1f} epochs on average "
                                             f"(best {v.best_epoch:.1f}), {v.train_s:.0f} s per model"
                                             for a, v in ep.iterrows()))
    if "grad_accum" in r:
        n_acc = int((r.drop_duplicates(["attack", "seed", "noa_train"]).grad_accum > 1).sum())
        L.append(f"- Models that needed gradient accumulation (GPU memory): {n_acc}")
    with open(os.path.join(RES, "E1_SUMMARY.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")

    tex = ["% E1 table body generated by code/exp/summarize_e1.py: attack & train/test & thesis TPR & ours & thesis TNR & ours \\\\"]
    for _, p in pairs.iterrows():
        tex.append(f"{p.attack} & {p.train // 1000}k/{p.test // 1000}k & {p.thesis_TPR:.2f} & "
                   f"${p.TPR_mean:.2f} \\pm {p.TPR_sd:.2f}$ & {p.thesis_TNR:.2f} & ${p.TNR_mean:.2f} \\pm {p.TNR_sd:.2f}$ \\\\")
    with open(os.path.join(RES, "e1_table.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print("\n".join(L[:6 + len(pairs) + 1]))


if __name__ == "__main__":
    main()
