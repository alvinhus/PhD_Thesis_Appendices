"""Numbers for the thesis from the additional control runs.

  1. E9 extended: CNN and learned baselines without the latency channel on the E2 grid
     (15, 17, 18 March 2019; seeds 0-2; 9k, 15k, 24k), paired with the nine-channel runs.
  2. E3/E7 for gradient-boosted trees (with/without latency) and the rules.
  3. E14: E1b for RLV with the last training hour as validation, paired with E1b.
  4. Failed-training counts over every CNN model reported.
Writes results/review_2026-11-30/summary.json and prints a report.

Run:  ~/.venvs/epfl-pmu/bin/python summarize_review_runs.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
OUT = os.path.join(R, "review_2026-11-30")
DAYS = ["2019-03-15", "2019-03-17", "2019-03-18"]
NOAS = [9000, 15000, 24000]
FAIL = 0.6  # best validation loss above this = failed to train (ln 2 = 0.693)


def p_test(d):
    d = pd.Series(d).dropna()
    d = d[d != 0]
    if len(d) < 2:
        return float("nan")
    return float(wilcoxon(d).pvalue)


def cnn_runs(path, date=None, seeds=(0, 1, 2), noas=NOAS):
    d = pd.read_csv(path)
    d = d[(d.matched == True) & d.seed.isin(seeds) & d.noa_train.isin(noas)]  # noqa: E712
    if date is not None:
        d = d.assign(date=date)
    return d


def e9_table():
    """Table 7 rows: 9-channel vs 8-channel for CNN, GBT, SVM_f (27 runs each: 3 days x 3 seeds x 3 noa)."""
    nine = pd.concat([cnn_runs(os.path.join(R, "E1_randhours", "runs.csv"), "2019-03-15")] +
                     [cnn_runs(os.path.join(R, "E2", d, "runs.csv"), d) for d in DAYS[1:]])
    eight = [cnn_runs(os.path.join(R, "E9_nolat_input", "runs.csv"), "2019-03-15")]
    for d in DAYS[1:]:
        f = os.path.join(R, "E9_nolat_input_E2", d, "runs.csv")
        if os.path.exists(f):
            eight.append(cnn_runs(f, d))
    eight = pd.concat(eight)
    b9 = pd.read_csv(os.path.join(R, "E2_baselines", "baseline_runs.csv"))
    f8 = os.path.join(R, "E2_baselines_nolat", "baseline_runs.csv")
    b8 = pd.read_csv(f8) if os.path.exists(f8) else b9.iloc[:0]
    rows, pairs = [], {}
    key = ["date", "seed", "noa"]
    for att in ("rlv", "ma"):
        c9 = nine[nine.attack == att].rename(columns={"noa_train": "noa"}).set_index(key)
        c8 = eight[eight.attack == att].rename(columns={"noa_train": "noa"}).set_index(key)
        sets = {("CNN", 9): c9, ("CNN", 8): c8}
        for m in ("hgb", "svm_f"):
            sets[(m, 9)] = b9[(b9.method == m) & (b9.attack == att)].set_index(key)
            sets[(m, 8)] = b8[(b8.method == m) & (b8.attack == att)].set_index(key)
        for (m, nch), x in sets.items():
            if len(x) == 0:
                continue
            fails = int((x.best_val_loss > FAIL).sum()) if "best_val_loss" in x else 0
            ok = x[x.best_val_loss <= FAIL] if "best_val_loss" in x else x
            rows.append(dict(attack=att, method=m, channels=nch, n=len(x), failed=fails,
                             TPR=x.TPR.mean() * 100, TNR=x.TNR.mean() * 100, precision=x.precision.mean() * 100,
                             MCC=x.MCC.mean(), MCC_min=x.MCC.min(), MCC_max=x.MCC.max(), MCC_sd=x.MCC.std(),
                             MCC_ok=ok.MCC.mean(), TPR_ok=ok.TPR.mean() * 100, TNR_ok=ok.TNR.mean() * 100))
        for m in ("CNN", "hgb", "svm_f"):
            a, b = sets.get((m, 9)), sets.get((m, 8))
            if a is None or b is None or len(b) == 0:
                continue
            dd = (b.MCC - a.MCC).dropna()
            if len(dd) == 0:
                continue
            per_sd = dd.groupby(level=[0, 1]).mean()
            pairs[f"{att}_{m}_8vs9"] = dict(n=len(dd), mean_diff=float(dd.mean()), lower=int((dd < 0).sum()),
                                            p=p_test(dd), n_seed_day=len(per_sd),
                                            lower_seed_day=int((per_sd < 0).sum()), p_seed_day=p_test(per_sd))
        # rules vs 8-channel CNN (the realistic comparison)
        fz = b9[(b9.method == ("freeze_5" if att == "rlv" else "mirror")) & (b9.attack == att)].set_index(key)
        if len(sets[("CNN", 8)]):
            dd = (fz.MCC - sets[("CNN", 8)].MCC).dropna()
            per_sd = dd.groupby(level=[0, 1]).mean()
            pairs[f"{att}_rule_vs_CNN8"] = dict(n=len(dd), mean_diff=float(dd.mean()), higher=int((dd > 0).sum()),
                                                p=p_test(dd), n_seed_day=len(per_sd),
                                                higher_seed_day=int((per_sd > 0).sum()), p_seed_day=p_test(per_sd))
    return pd.DataFrame(rows), pairs


def crossday():
    f = os.path.join(R, "E3E7_baselines", "crossday_baselines.csv")
    if not os.path.exists(f):
        return None, None, None
    b = pd.read_csv(f)
    c = pd.read_csv(os.path.join(R, "E3E7E8", "crossday_runs.csv"))
    c = c[c.test_type == "same attack"].assign(method="cnn")
    t = pd.read_csv(os.path.join(R, "E3E7E8", "training.csv"))
    failed = {(r.train_day, r.attack, r.seed) for r in t.itertuples() if r.best_val_loss > FAIL}
    c["failed"] = [(r.train_day, r.model_attack, r.seed) in failed for r in c.itertuples()]
    learned = pd.concat([c, b[b.train_day.notna() & (b.train_day != "")]], ignore_index=True)
    learned["failed"] = learned["failed"].fillna(False).astype(bool)
    rows = []
    for (m, att), x in learned.groupby(["method", "model_attack"]):
        ok = x[~x.failed]
        rows.append(dict(method=m, attack=att, evals=len(x), evals_ok=len(ok),
                         MCC_mean=x.MCC.mean(), MCC_median=x.MCC.median(), MCC_min=x.MCC.min(),
                         MCC_mean_ok=ok.MCC.mean(), TPR=x.TPR.mean() * 100, TNR=x.TNR.mean() * 100,
                         TNR_median=x.TNR.median() * 100,
                         MCC_gap12=ok[ok.gap_days.abs() <= 2].MCC.mean(), MCC_gap28=ok[ok.gap_days.abs() >= 28].MCC.mean(),
                         alarms_median=ok.alarms.median(), alarms_q1=ok.alarms.quantile(.25),
                         alarms_q3=ok.alarms.quantile(.75), alarms_max=ok.alarms.max(),
                         share_fill=ok.alarms_filled.sum() / max(ok.alarms.sum(), 1) * 100,
                         share_trans=ok.alarms_transient.sum() / max(ok.alarms.sum(), 1) * 100,
                         share_spike=ok.alarms_spike.sum() / max(ok.alarms.sum(), 1) * 100,
                         share_none=ok.alarms_none.sum() / max(ok.alarms.sum(), 1) * 100))
    rules = b[b.train_day.isna() | (b.train_day == "")]
    rrows = []
    for (m, att), x in rules.groupby(["method", "model_attack"]):
        rrows.append(dict(method=m, attack=att, evals=len(x), TPR=x.TPR.mean() * 100, TNR=x.TNR.mean() * 100,
                          MCC_mean=x.MCC.mean(), MCC_min=x.MCC.min(),
                          alarms_median=x.drop_duplicates("test_day").alarms.median(),
                          alarms_max=x.drop_duplicates("test_day").alarms.max(),
                          alarms_total=x.drop_duplicates("test_day").alarms.sum(),
                          fill_total=x.drop_duplicates("test_day").alarms_filled.sum()))
    # paired: GBT vs CNN on the same (train day, seed, test day)
    pairs = {}
    k = ["train_day", "seed", "test_day"]
    for att in ("rlv", "ma"):
        cn = c[(c.model_attack == att) & ~c.failed].set_index(k).MCC
        for m in ("gbt", "gbt_nolat"):
            g = b[(b.method == m) & (b.model_attack == att)].set_index(k).MCC
            dd = (g - cn).dropna()
            if len(dd):
                per = dd.groupby(level=[0, 1]).mean()
                pairs[f"{att}_{m}_vs_cnn"] = dict(n=len(dd), mean_diff=float(dd.mean()), higher=int((dd > 0).sum()),
                                                  n_models=len(per), higher_models=int((per > 0).sum()),
                                                  p_models=p_test(per))
    return pd.DataFrame(rows), pd.DataFrame(rrows), pairs


def e14():
    f = os.path.join(R, "E1b_valhour", "runs.csv")
    if not os.path.exists(f):
        return None
    v = cnn_runs(f, seeds=range(10))
    v = v[v.attack == "rlv"].set_index(["seed", "noa_train"])
    e = cnn_runs(os.path.join(R, "E1_randhours", "runs.csv"), seeds=range(10))
    e = e[e.attack == "rlv"].set_index(["seed", "noa_train"])
    out = {}
    for m in ("TPR", "TNR", "precision", "MCC", "epochs_run", "best_epoch"):
        dd = (v[m] - e[m]).dropna()
        per = dd.groupby(level=0).mean()
        out[m] = dict(e1b=float(e.loc[dd.index, m].mean()), valhour=float(v.loc[dd.index, m].mean()),
                      diff=float(dd.mean()), n=len(dd), higher=int((dd > 0).sum()), p=p_test(dd),
                      seeds_higher=int((per > 0).sum()), p_seed=p_test(per))
    out["by_noa"] = {int(n): dict(TNR_e1b=float(e.xs(n, level=1).TNR.mean()), TNR_vh=float(v.xs(n, level=1).TNR.mean()),
                                  MCC_e1b=float(e.xs(n, level=1).MCC.mean()), MCC_vh=float(v.xs(n, level=1).MCC.mean()),
                                  TPR_e1b=float(e.xs(n, level=1).TPR.mean()), TPR_vh=float(v.xs(n, level=1).TPR.mean()))
                     for n in NOAS if n in v.index.get_level_values(1)}
    out["failed"] = int((v.best_val_loss > FAIL).groupby(level=[0, 1]).first().sum())
    return out


def failed_counts():
    """Models (unique per experiment, attack, seed, training density[, day]) and failures."""
    specs = {"E1": "E1/runs.csv", "E1b": "E1_randhours/runs.csv", "E1c": "E1c/runs.csv",
             "E2": "E2/*/runs.csv", "E9_attack": "E9_nolat_attack/runs.csv", "E9_input": "E9_nolat_input/runs.csv",
             "E9_input_E2": "E9_nolat_input_E2/*/runs.csv", "E10": "E10_deadch/*/runs.csv",
             "E13": "E13_alvin_csv/**/runs.csv", "E14": "E1b_valhour/runs.csv"}
    out = {}
    for name, pat in specs.items():
        fs = glob.glob(os.path.join(R, pat), recursive=True)
        if not fs:
            continue
        frames = []
        for f in fs:
            x = pd.read_csv(f)
            if "best_val_loss" not in x:
                continue
            frames.append(x.assign(src=f))
        if not frames:
            continue
        x = pd.concat(frames)
        u = x.drop_duplicates(["src", "attack", "seed", "noa_train"])
        for att in ("rlv", "ma"):
            ua = u[u.attack == att]
            if len(ua):
                out.setdefault(att, {})[name] = dict(models=len(ua), failed=int((ua.best_val_loss > FAIL).sum()))
    t = pd.read_csv(os.path.join(R, "E3E7E8", "training.csv"))
    for att in ("rlv", "ma"):
        ta = t[t.attack == att]
        out.setdefault(att, {})["E3"] = dict(models=len(ta), failed=int((ta.best_val_loss > FAIL).sum()))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    t7, p7 = e9_table()
    print("== E2/E9: nine vs eight channels (27 runs per row where complete)")
    print(t7.round(3).to_string(index=False))
    print(json.dumps(p7, indent=1))
    t7.to_csv(os.path.join(OUT, "e2_e9_channels.csv"), index=False)
    res["e9_pairs"] = p7
    cd, rl, pc = crossday()
    if cd is not None:
        print("== E3/E7 learned (CNN, GBT)")
        print(cd.round(3).to_string(index=False))
        print("== E3/E7 rules")
        print(rl.round(3).to_string(index=False))
        print(json.dumps(pc, indent=1))
        cd.to_csv(os.path.join(OUT, "e3_e7_learned.csv"), index=False)
        rl.to_csv(os.path.join(OUT, "e3_e7_rules.csv"), index=False)
        res["crossday_pairs"] = pc
    e = e14()
    if e is not None:
        print("== E14")
        print(json.dumps(e, indent=1))
        res["e14"] = e
    fc = failed_counts()
    print("== failed-training counts")
    print(json.dumps(fc, indent=1))
    res["failed"] = fc
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
