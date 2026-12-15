#!/usr/bin/env python3
"""Provenance of the ICAT 2022 (RLV, thesis 4.1) and BalkanCom 2022 (Mirroring, thesis 4.2) results.

Reads the run logs (.out) and notebooks of the 2022 studies in the shared archive
(AH-Dataset/March15thAllAttacked_and_Original/15.attacked.tar.gz, folder 2019-MAR-15, scripts and logs
only). For every published point it lists all run sets of the same scenario and density, with
their number of runs, date, mean TPR/TNR/accuracy, and marks the sets that equal the published point.

Published values: TPR/TNR read from the published figures (tolerance 1.5 points); test accuracies
from Table 4.1 of the thesis (= Table I of the ICAT paper), to the printed precision.

  /usr/bin/python3 -I icat_balkancom_provenance.py <path to extracted 2019-MAR-15 folder>
Writes results/E13_alvin_csv/icat_balkancom_provenance.csv.
"""
import ast
import csv
import datetime as dt
import glob
import json
import os
import re
import statistics as st
import sys

D = [500, 1000, 1500, 2000, 2500, 3000]
# series: (folders/globs relative to root, published TPR, published TNR or None, published test accuracy or None)
SERIES = {
    "ICAT 50+ CNN": (["50+ Attack Dataset/*.out"],
                     [69, 48.5, 80, 92.5, 86, 88], [98, 98.3, 99.8, 72.3, 96.8, 97.7],
                     [.98, .98, .995, .74, .96, .98]),
    "ICAT 10-40 CNN": (["10-40 AD/500_CNN_Best.out", "10-40 AD/Frame CNN/*.out",
                        "10-40 AD/Frame CNN/CNN_128_128_25_20/*.out", "10-40 AD/Frame CNN/CNN_256/*.out"],
                       [28, 52.5, 69.3, 77, 72.3, 76.2], [97, 95.2, 90.7, 86.4, 91.6, 84.4],
                       [.97, .95, .90, .87, .91, .84]),
    "ICAT 50+ SVM_f": (["50+ Attack Dataset/Frame SVM/*_SVM.ipynb"],
                       [64, 76, 83, 85, 91, 90], None, [.996, .998, .998, .997, .997, .998]),
    "ICAT 10-40 SVM_f": (["10-40 AD/Frame SVM/*_SVM.ipynb"],
                         [29, 22, 27, 35, 34, 35], [89.5, 96.5, 94.6, 93.6, 92.6, 90.9],
                         [.89, .96, .93, .92, .90, .89]),
    "BalkanCom 50+": (["Mirror Spoofing/Frame CNN/ScenarioI(50+)/Paper-CNN/*.out",
                       "Mirror Spoofing/Frame CNN/ScenarioI(50+)/*.out"],
                      [1.5, 2, 1.5, 5.5, 3.3, 5.5], None, None),
    "BalkanCom Perfect": (["Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/Peper-Train_Test/*.out",
                           "Mirror Spoofing/Frame CNN - Scenario II/*.out",
                           "Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/*.out"],
                          [0.5, 25.5, 79, 84.5, 89.8, 90.3], None, None),
    "BalkanCom Perfect-50+": (["Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/Paper-Train_Test_ScenarioI(50+)/*.out",
                               "Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/Test_ScenarioI(50+)/*.out"],
                              [0, 10.5, 46.5, 58, 69, 73], None, None),
    "BalkanCom Augmented Perfect-50+": (
        ["Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/Paper-Train_Augment_Test_ScenarioI(50+)/*.out",
         "Mirror Spoofing/Frame CNN/ScenarioII(Perfect)/Train_Augment_Test_ScenarioI(50+)/*.out"],
        [0, 48, 91.5, 92.5, 92.5, 95], None, None),
}
TOL = 1.5


def runs_out(path):
    """Test results of one .out log, as a list of run sets [(label, [(TPR, TNR, accuracy)], date)].
    A log that trained networks of different size is split into one set per size."""
    t = open(path, encoding="utf-8", errors="ignore").read()
    date = (re.findall(r"Started to train (\S+)", t) or [""])[0]
    if "Started to train" in t and "Test_TPR = " in t:  # ICAT scripts: model summary, then one run
        sets = {}
        for params, chunk in re.findall(r"Total params: ([0-9,]+)(.*?)(?=Total params: |\Z)", t, re.S):
            m = re.search(r"Test_TPR = ([0-9.]+) \*\*\* Test_TNR = ([0-9.]+)", chunk)
            if m:
                pre = chunk[:m.start()]
                acc = re.findall(r"Accuracy ([0-9.]+)", pre)
                sets.setdefault(params, []).append(
                    (float(m.group(1)) * 100, float(m.group(2)) * 100, float(acc[-1]) if acc else None))
        lab = (lambda p: f" [{p} params]") if len(sets) > 1 else (lambda p: "")
        return [(lab(p), r, date) for p, r in sets.items()]
    tp = re.findall(r"Test_TPRs\s*=\s*(\[[^\]]*\])", t)
    if tp:  # BalkanCom scripts print the list of all test results at the end
        tn = re.findall(r"Test_TNRs\s*=\s*(\[[^\]]*\])", t)
        ac = re.findall(r"Test accuracies\s*=\s*(\[[^\]]*\])", t)
        tp, tn = ast.literal_eval(tp[-1]), ast.literal_eval(tn[-1]) if tn else []
        ac = ast.literal_eval(ac[-1]) if ac else []
        return [("", [(a * 100, (tn[i] * 100 if i < len(tn) else None), (ac[i] if i < len(ac) else None))
                      for i, a in enumerate(tp)], date)]
    # early BalkanCom scripts: "<n> Scenario ... Mirror Model ... - Test Evaluation" followed by "TPR = .. *** TNR = .."
    r = [(float(m.group(2)) * 100, float(m.group(3)) * 100, float(m.group(1))) for m in re.finditer(
        r"Mirror Model[^\n]*- Test Evaluation.*?Accuracy ([0-9.]+).*?\nTPR = ([0-9.]+) \*\*\* TNR = ([0-9.]+)", t, re.S)]
    return [("", r, date)] if r else []


def runs_svm(path):
    """SVM_f notebook: one run; test TPR, TNR, accuracy and the C, gamma used."""
    nb = json.load(open(path, encoding="utf-8"))
    res, date, par = [], "", ""
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        m = re.search(r"^[^#\n]*SVC\(kernel='rbf', C ?= ?([\w.]+), ?gamma ?= ?([\w.]+)", src, re.M)
        if m:
            par = f"C={m.group(1)} gamma={m.group(2)}"
        outs = "".join("".join(o.get("text", [])) if "text" in o else "".join(o.get("data", {}).get("text/plain", []))
                       for o in c.get("outputs", []))
        date = date or (re.findall(r"Started to train (\S+)", outs) or [""])[0]
        for m in re.finditer(r"Accuracy ([0-9.]+).*?Test TPR = ([0-9.]+) \*+ Test TNR = ([0-9.]+)", outs, re.S):
            res.append((float(m.group(2)) * 100, float(m.group(3)) * 100, float(m.group(1))))
    return [("", res, date + (" " + par if par else ""))] if res else []


def density(path):
    m = re.match(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else None


def main():
    root = sys.argv[1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "E13_alvin_csv",
                       "icat_balkancom_provenance.csv")
    rows = []
    for name, (globs, ptpr, ptnr, pacc) in SERIES.items():
        files = sorted({f for g in globs for f in glob.glob(os.path.join(root, g)) if "checkpoint" not in f})
        for i, d in enumerate(D):
            cands = []
            for f in files:
                if density(f) != d:
                    continue
                for lab, r, date in (runs_svm(f) if f.endswith(".ipynb") else runs_out(f)):
                    tp = [x[0] for x in r]
                    tn = [x[1] for x in r if x[1] is not None]
                    ac = [x[2] for x in r if x[2] is not None]
                    cands.append(dict(series=name, rows_per_hour=d, published_TPR=ptpr[i],
                                      published_TNR=ptnr[i] if ptnr else "", published_acc=pacc[i] if pacc else "",
                                      file=os.path.relpath(f, root) + lab, runs=len(r), date=date,
                                      TPR=round(st.mean(tp), 1), TPR_sd=round(st.stdev(tp), 1) if len(tp) > 1 else 0,
                                      TPR_min=round(min(tp), 1), TPR_max=round(max(tp), 1),
                                      TNR=round(st.mean(tn), 1) if tn else "", acc=round(st.mean(ac), 3) if ac else ""))
            for c in cands:
                ok = abs(c["TPR"] - ptpr[i]) <= TOL
                if ptnr and c["TNR"] != "":
                    ok = ok and abs(c["TNR"] - ptnr[i]) <= TOL
                c["matches_published"] = ok
                c["rank_by_TPR"] = 1 + sum(o["TPR"] > c["TPR"] for o in cands)
                c["candidates"] = len(cands)
                rows.append(c)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['series']:32s} {r['rows_per_hour']:5d} pub {r['published_TPR']:5}/{r['published_TNR']!s:5} "
              f"{'MATCH' if r['matches_published'] else '     '} {r['file'][-46:]:46s} n={r['runs']:2d} "
              f"TPR {r['TPR']:5.1f}±{r['TPR_sd']:4.1f} TNR {r['TNR']!s:5} acc {r['acc']!s:5} "
              f"rank {r['rank_by_TPR']}/{r['candidates']}")
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
