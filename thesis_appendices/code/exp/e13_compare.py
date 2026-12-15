#!/usr/bin/env python3
"""E11-E13: what produces the RLV true negative rates of Table 4.2 (91-98 %)?

Collects, for RLV at 9k, 15k and 24k rows per hour (matched densities, 15 March 2019, night training hours
unless stated), the TPR and TNR of
  E1    our pipeline, time-aligned data (seeds 0-4 of the ten)
  E1c   our pipeline, our emulation of the thesis CSV construction
  E11a  frame-level shuffled split;  E11b  whole-day normalization;  E11c  per-frame normalization
  E12   the published Appendix A code as is (TensorFlow 2.15.1, CPU; unseeded repetitions)
  E12t  the same script on Keras 3 / PyTorch (GPU, two accumulated half-batches of 256)
  E13   our pipeline on the per-PMU CSVs written by the original ConcatenatePMUdata.py
  E13b  as E13 with the all-zero rows forward-filled;  E13c  as E13 with zero rows left out of the
        normalization statistics
and the single runs of Table 4.2. Writes results/E13_alvin_csv/e11_e13_summary.csv and prints a table plus
paired Wilcoxon tests (E1 vs E13, E13 vs E13b, E13 vs E13c) and one-sided exact permutation tests of the
unpaired comparisons.
  ~/.venvs/epfl-pmu/bin/python e13_compare.py
"""
import itertools
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
NOAS = (9000, 15000, 24000)
THESIS = {9000: (92.11, 90.91), 15000: (93.72, 97.60), 24000: (92.82, 97.57)}


def ours(rel, label):
    d = pd.read_csv(os.path.join(RES, rel))
    d = d[(d.attack == "rlv") & (d.matched == True) & d.seed.isin(range(5)) & d.noa_train.isin(NOAS)]  # noqa: E712
    return pd.DataFrame(dict(variant=label, noa=d.noa_train, rep=d.seed, TPR=d.TPR * 100, TNR=d.TNR * 100))


def alvin(rel, label):
    rows = []
    with open(os.path.join(RES, rel)) as fh:
        for line in fh:
            noa, rep = line.split(",")[:2]
            tpr = float(re.search(r"TPR = ([0-9.]+)", line).group(1))
            tnr = float(re.search(r"TNR = ([0-9.]+)", line).group(1))
            rows.append(dict(variant=label, noa=int(noa), rep=int(rep), TPR=tpr * 100, TNR=tnr * 100))
    return pd.DataFrame(rows)


def perm_greater(x, y):
    """One-sided exact permutation p-value for mean(x) > mean(y)."""
    x, y = list(x), list(y)
    allv, k = x + y, len(x)
    obs = np.mean(x) - np.mean(y)
    cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), k):
        s = [allv[i] for i in idx]
        r = [allv[i] for i in range(len(allv)) if i not in idx]
        tot += 1
        cnt += (np.mean(s) - np.mean(r)) >= obs - 1e-12
    return cnt / tot


def main():
    parts = [ours("E1/runs.csv", "E1"), ours("E1c/runs.csv", "E1c"),
             ours("E11_procedures/frames/runs.csv", "E11a"), ours("E11_procedures/daynorm/runs.csv", "E11b"),
             ours("E11_procedures/framenorm/runs.csv", "E11c"),
             alvin("E12_alvin_code/raw_lines.csv", "E12"), alvin("E12t_alvin_code_torch/raw_lines.csv", "E12t"),
             ours("E13_alvin_csv/runs.csv", "E13"), ours("E13_alvin_csv/ffill/runs.csv", "E13b"),
             ours("E13_alvin_csv/statsnozero/runs.csv", "E13c")]
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(os.path.join(RES, "E13_alvin_csv", "e11_e13_runs.csv"), index=False)
    s = d.groupby(["variant", "noa"]).agg(n=("TNR", "size"), TPR=("TPR", "mean"), TNR=("TNR", "mean"),
                                          TNR_min=("TNR", "min"), TNR_max=("TNR", "max")).round(1)
    s.to_csv(os.path.join(RES, "E13_alvin_csv", "e11_e13_summary.csv"))
    order = ["E1", "E1c", "E11a", "E11b", "E11c", "E12", "E12t", "E13", "E13b", "E13c"]
    print("variant | " + " | ".join(f"{n // 1000}k TPR/TNR [TNR range] (n)" for n in NOAS))
    print("thesis  | " + " | ".join(f"{THESIS[n][0]:.1f}/{THESIS[n][1]:.1f}" for n in NOAS))
    for v in order:
        cells = []
        for n in NOAS:
            r = s.loc[(v, n)]
            cells.append(f"{r.TPR:.1f}/{r.TNR:.1f} [{r.TNR_min:.1f}-{r.TNR_max:.1f}] ({int(r.n)})")
        print(f"{v:7s} | " + " | ".join(cells))
    piv = d.pivot_table(index=["noa", "rep"], columns="variant", values="TNR")
    for a, b in (("E1", "E13"), ("E13", "E13b"), ("E13", "E13c"), ("E1", "E11c"), ("E1", "E11a")):
        dd = (piv[b] - piv[a]).dropna()
        print(f"paired {a} -> {b}: TNR {dd.mean():+.1f} points, {int((dd > 0).sum())}/{len(dd)} higher, "
              f"Wilcoxon p = {wilcoxon(dd).pvalue:.4f}")
    for n in NOAS:
        e12 = d[(d.variant == "E12") & (d.noa == n)].TNR
        e12t = d[(d.variant == "E12t") & (d.noa == n)].TNR
        e1 = d[(d.variant == "E1") & (d.noa == n)].TNR
        print(f"{n // 1000}k: P(E12 > E1) = {perm_greater(e12, e1):.3f}; P(E12t > E1) = {perm_greater(e12t, e1):.3f}; "
              f"thesis TNR {THESIS[n][1]} within E12 range: {e12.min() <= THESIS[n][1] <= e12.max()}, "
              f"E12t: {e12t.min() <= THESIS[n][1] <= e12t.max()}, "
              f"E13: {d[(d.variant == 'E13') & (d.noa == n)].TNR.max() >= THESIS[n][1]}")


if __name__ == "__main__":
    main()


def sd_inflation():
    """Training-hour SD of each channel in the original CSVs (with the zero rows) over the SD of the same CSVs with the
    zero rows forward-filled (E13b), and the number of all-zero rows per PMU in the six training hours."""
    import epfl_data as ed
    csv = os.environ.get("EPFL_ALVIN_CSV", "/mnt/16TB/EPFL-PMU/alvin_published/csv/2019-MAR-15")
    TR = 6 * 180000
    rows = []
    for p in (1, 2, 3, 4, 5, 6, 10):
        a = pd.read_csv(os.path.join(csv, f"PMUID{p:02d}.csv")).to_numpy(np.float64)[:TR]
        z = (a == 0).all(axis=1)
        b = a.copy()
        for r in np.flatnonzero(z):
            if r > 0:
                b[r] = b[r - 1]
        ratio = a.std(axis=0, ddof=1) / b.std(axis=0, ddof=1)
        rows.append(dict(pmu=p, zero_rows_train=int(z.sum()), **{f: round(float(x), 2) for f, x in zip(ed.FEATURES, ratio)}))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "E13_alvin_csv", "sd_inflation.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__" and os.environ.get("E13_SD"):
    sd_inflation()
