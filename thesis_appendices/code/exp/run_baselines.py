"""E2 baselines on the same attacked days as the CNNs (E1b protocol: six seeded random training hours).

Methods (thesis §5.6.4):
  svm_f     the thesis' frame SVM: per-frame standard deviation of every standardized channel,
            RBF kernel, C = 80, gamma = 0.05 (Code/SVMCode.py)
  hgb       gradient-boosted trees on per-frame features of every channel (std, range, mean and
            max |first difference|, zero first differences, longest run of identical values,
            lag-1 autocorrelation, time-reversal score) plus an inter-PMU deviation per channel
  freeze_k  no training: a frame is flagged when one PMU repeats all its measurement channels
            (latency excluded, the PDC measures it) for at least k consecutive rows
  mirror    no training: a frame is flagged when, for one PMU, the second half of the frame is
            exactly the reversed first half in every measurement channel
The attacked data are generated exactly as in run_e1.py (same seed, hour order and placement), so
the comparison with the CNN runs of E1b / E2 is paired.

Run: /usr/bin/python3 -I run_baselines.py --date 2019-03-15 --seeds 0-2 --noa 9000,15000,24000
"""
import argparse
import csv
import datetime
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402

TR = 6 * attacks.HOUR_ROWS


def metrics(y, score, thr=0.5):
    from sklearn.metrics import average_precision_score
    p = score >= thr
    y = y.astype(bool)
    TP = int((p & y).sum()); FP = int((p & ~y).sum()); TN = int((~p & ~y).sum()); FN = int((~p & y).sum())
    d = lambda a, b: a / b if b else float("nan")  # noqa: E731
    prec, tpr = d(TP, TP + FP), d(TP, TP + FN)
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return dict(TP=TP, FP=FP, TN=TN, FN=FN, TPR=tpr, TNR=d(TN, TN + FP), precision=prec,
                F1=d(2 * prec * tpr, prec + tpr) if TP else 0.0, MCC=(TP * TN - FP * FN) / den if den else 0.0,
                PR_AUC=float(average_precision_score(y, score)) if 0 < y.sum() < y.size else float("nan"))


def permute_hours_inplace(A, order):
    done = np.zeros(len(order), bool)
    for start in range(len(order)):
        if done[start]:
            continue
        tmp = A[start].copy()
        i = start
        while True:
            j = int(order[i])
            done[i] = True
            if j == start:
                A[i] = tmp
                break
            A[i] = A[j]
            i = j


def longest_run(eq):
    """eq: [n, T, ...] bool; longest run of True along axis 1 -> [n, ...] (in steps)."""
    cur = np.zeros(eq.shape[:1] + eq.shape[2:], np.int16)
    best = cur.copy()
    for t in range(eq.shape[1]):
        cur = np.where(eq[:, t], cur + 1, 0).astype(np.int16)
        np.maximum(best, cur, out=best)
    return best


def frame_features(fr, P, F):
    """fr: [n, 50, P*F] standardized -> [n, P*F*9] features."""
    n = fr.shape[0]
    d = np.diff(fr, axis=1)
    ad = np.abs(d)
    x0 = fr - fr.mean(axis=1, keepdims=True)
    var = (x0 ** 2).mean(axis=1) + 1e-12
    ac1 = (x0[:, 1:] * x0[:, :-1]).mean(axis=1) / var
    a, b = x0[:, :25], x0[:, 49:24:-1]
    rev = (a * b).mean(axis=1) / (np.sqrt((a ** 2).mean(axis=1) * (b ** 2).mean(axis=1)) + 1e-12)
    g = fr.reshape(n, 50, P, F)
    med = np.median(g, axis=2, keepdims=True)
    inter = (g - med).std(axis=1).reshape(n, P * F)
    feats = [fr.std(axis=1), np.ptp(fr, axis=1), ad.mean(axis=1), ad.max(axis=1), (d == 0).sum(axis=1),
             longest_run(d == 0), ac1, rev, inter]
    return np.concatenate(feats, axis=1).astype(np.float32)


def rules(raw_fr, P, F, meas):
    """raw_fr: [n, 50, P*F] unstandardized. Returns {name: [n] score}."""
    n = raw_fr.shape[0]
    g = raw_fr.reshape(n, 50, P, F)[:, :, :, meas]
    same = (np.diff(g, axis=1) == 0).all(axis=3)            # [n, 49, P] all measurement channels repeat
    run = longest_run(same).max(axis=1) + 1                 # longest frozen run in rows, worst PMU
    mir = (g[:, 25:] == g[:, 24::-1][:, :25]).all(axis=(1, 3)).any(axis=1)
    out = {f"freeze_{k}": (run >= k).astype(np.float32) for k in (5, 10, 25)}
    out["mirror"] = mir.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2019-03-15")
    ap.add_argument("--pmus", default="1,2,3,4,5,6,10")
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", default="9000,15000,24000")
    ap.add_argument("--methods", default="svm_f,hgb,rules")
    ap.add_argument("--features", default=",".join(ed.FEATURES),
                    help="channels per PMU; leave out latency for the 8-channel (latency-excluded) runs")
    ap.add_argument("--res", default=os.path.join(HERE, "..", "..", "results", "E2_baselines"))
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.svm import SVC
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    pids = [int(p) for p in a.pmus.split(",")]
    k = pids.index(a.target)
    methods = a.methods.split(",")
    os.makedirs(a.res, exist_ok=True)
    out_csv = os.path.join(os.path.abspath(a.res), "baseline_runs.csv")
    features = a.features.split(",")
    X, present, infos = ed.load_day(a.date, pids, features)
    P, F = X.shape[1], X.shape[2]
    meas = [i for i, f in enumerate(features) if f != "latency"]
    base = X.reshape(ed.ROWS_PER_DAY, P * F)
    tc = slice(k * F, (k + 1) * F)
    cur = np.arange(24)
    log = open(os.path.join(a.res, "log.txt"), "a", buffering=1)

    def say(*m):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m)
        print(line, flush=True)
        log.write(line + "\n")

    for seed in seeds:
        want = attacks.seed_for(seed, "hours").permutation(24)
        rel = np.argsort(cur)[want]
        permute_hours_inplace(base.reshape(24, -1), rel)
        cur = want
        for kind in a.attacks.split(","):
            fn = attacks.mirror if kind == "ma" else attacks.rlv
            for noa in [int(x) for x in a.noa.split(",")]:
                t0 = time.time()
                xa, lab, _ = fn(X[:, k, :], noa, attacks.seed_for(seed, kind, noa, "attack"))
                y = ed.frame_labels(lab)
                day = base.copy()
                day[:, tc] = xa
                del xa
                ytr, yte = y[:TR // 50], y[TR // 50:]
                rows = []
                mu = day[:TR].mean(axis=0, dtype=np.float64).astype(np.float32)
                sd = day[:TR].std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
                sd[sd == 0] = 1
                fr_raw = ed.frames(day)[..., 0]                       # [frames, 50, C] view
                if "rules" in methods:
                    sc = {m_: np.empty(y.size, np.float32) for m_ in ("freeze_5", "freeze_10", "freeze_25", "mirror")}
                    for c0 in range(0, y.size, 8192):
                        r = rules(fr_raw[c0:c0 + 8192], P, F, meas)
                        for m_ in sc:
                            sc[m_][c0:c0 + 8192] = r[m_]
                    for m_, s_ in sc.items():
                        rows.append(dict(method=m_, fit_s=0.0, **metrics(yte, s_[TR // 50:])))
                if "svm_f" in methods or "hgb" in methods:
                    std_f = np.empty((y.size, P * F), np.float32)
                    feats = None
                    for c0 in range(0, y.size, 4096):
                        zc = (fr_raw[c0:c0 + 4096] - mu) / sd
                        std_f[c0:c0 + 4096] = zc.std(axis=1, ddof=1)
                        if "hgb" in methods:
                            fc = frame_features(zc, P, F)
                            if feats is None:
                                feats = np.empty((y.size, fc.shape[1]), np.float32)
                            feats[c0:c0 + 4096] = fc
                    if "svm_f" in methods:
                        t1 = time.time()
                        clf = SVC(kernel="rbf", C=80, gamma=0.05)
                        clf.fit(std_f[:TR // 50], ytr)
                        s_ = clf.predict(std_f[TR // 50:]).astype(np.float32)
                        rows.append(dict(method="svm_f", fit_s=round(time.time() - t1, 1), **metrics(yte, s_)))
                    if "hgb" in methods:
                        t1 = time.time()
                        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                                             early_stopping=True, validation_fraction=0.2,
                                                             random_state=seed)
                        clf.fit(feats[:TR // 50], ytr)
                        s_ = clf.predict_proba(feats[TR // 50:])[:, 1].astype(np.float32)
                        rows.append(dict(method="hgb", fit_s=round(time.time() - t1, 1), **metrics(yte, s_)))
                    del std_f, feats
                del day, fr_raw
                for r in rows:
                    r.update(date=a.date, seed=seed, attack=kind, noa=noa, target=a.target, n_features=len(features),
                             train_hours=" ".join(map(str, sorted(want[:6].tolist()))), prevalence=float(yte.mean()))
                new = not os.path.exists(out_csv)
                with open(out_csv, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                say(f"{a.date} s{seed} {kind} {noa}: " + "; ".join(
                    f"{r['method']} TPR {r['TPR']:.3f} TNR {r['TNR']:.3f} MCC {r['MCC']:.3f}" for r in rows)
                    + f" ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
