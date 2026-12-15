"""E3 same-day control and a threshold sweep.

The E3 models of run_crossday.py are trained on six seeded random hours of one day and tested on
*other* days, so the earlier "0.84 on the training day" came from E1b models of three March days
while the "0.75" came from models of eight days. That is not a like-for-like pair. This script scores
every saved E3 model on the 18 held-out hours of its *own* training day, giving the paired same-day
number for each model, and at the same time reports MCC and the alarm count at several thresholds.

Nothing is retrained: the saved weights and normalization statistics are loaded as they are.

Run: KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python run_sameday_e3.py --seeds 0-2
"""
import argparse
import csv
import datetime
import gc
import json
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402
from run_e1 import build_model, metrics, metrics as _m  # noqa: E402
from run_crossday import score_frames, keep_positive, frame_flags, train_rows  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FR_HOUR = H // ed.FPS
FR_DAY = ed.ROWS_PER_DAY // ed.FPS
THRS = (0.5, 0.7, 0.9, 0.95, 0.99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C7")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--train-days", default=None)
    # The same-day control is also needed for the runs that changed the compromised
    # PMU (E16b) or the normalization (E17), so both options have to be mirrored from
    # run_crossday.py. They must match the run whose saved models --big points at.
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--norm", choices=("train", "frame"), default="train")
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E3_sameday"))
    ap.add_argument("--big", default=os.environ.get("EPFL_BIG", "/data/AH-PMU-Data/EPFL-PMU/experiments") + "/E3E7E8")
    a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [a.seeds.split("-")[0]])[:2]
    seeds = list(range(int(lo), int(hi) + 1))

    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    cfg = dl["configs"][a.config]
    pids = cfg["pmus"]
    target = a.target if a.target is not None else cfg["target"]
    k = pids.index(target)
    train_days = a.train_days.split(",") if a.train_days else dl["experiments"]["E6"]["per_config"][a.config]
    kinds = a.attacks.split(",")
    os.makedirs(a.res, exist_ok=True)
    transients = pd.read_csv(os.path.join(ROOT, "data_inventory", "network_transients.csv"))

    import keras
    import torch
    P, F = len(pids), len(ed.FEATURES)
    templates = {kind: build_model(kind, (ed.FPS, P * F, 1), 1) for kind in kinds}
    out_csv = os.path.join(a.res, "sameday_runs.csv")
    rows = []
    for day in train_days:
        t0 = time.time()
        X, present, _ = ed.load_day(day, pids)
        F = X.shape[2]
        base = X.reshape(ed.ROWS_PER_DAY, P * F)
        flags = frame_flags(X, present, day, transients)
        # the day attacked once per (attack, seed), with the *test* attack seed of run_crossday
        att = {}
        for kind in kinds:
            for seed in seeds:
                fn = attacks.mirror if kind == "ma" else attacks.rlv
                xa, lab, _ = fn(X[:, k, :], a.noa, attacks.seed_for(seed, kind, a.noa, "attack", "test", day))
                att[(kind, seed)] = keep_positive(xa, lab)
                del xa
        for kind in kinds:
            for seed in seeds:
                tag = f"{day}_{kind}_s{seed}"
                wf = os.path.join(a.big, "models", tag + ".weights.h5")
                nf = os.path.join(a.big, "models", tag + "_norm.npz")
                if not (os.path.exists(wf) and os.path.exists(nf)):
                    print(f"missing model {tag}", flush=True)
                    continue
                m = templates[kind]
                m.load_weights(wf)
                nz = np.load(nf)
                mu, sd = nz["mu"].astype(np.float32), nz["sd"].astype(np.float32)
                # the six hours this model trained on, exactly as train_rows picked them
                hours = sorted(attacks.seed_for(seed, "hours").permutation(24)[:6].tolist())
                held = np.array([h for h in range(24) if h not in hours])
                hf = np.concatenate([np.arange(h * FR_HOUR, (h + 1) * FR_HOUR) for h in held])
                hf.sort()
                in_held = np.zeros(FR_DAY, bool)
                in_held[hf] = True

                s_auth_held = score_frames(m, mu, sd, base, hf, norm=a.norm)
                y_all, pos, xa_rows = att[(kind, seed)]
                # positives that fall in the held-out hours, and their rows
                keep = in_held[pos]
                pos_h = pos[keep]
                idx = np.flatnonzero(keep)
                rowsel = (idx[:, None] * ed.FPS + np.arange(ed.FPS)[None, :]).ravel()
                s_pos = score_frames(m, mu, sd, base, pos_h, xa_rows[rowsel], k, F, norm=a.norm)
                # assemble the score vector over the held-out frames only
                order = {f: i for i, f in enumerate(hf)}
                sc = s_auth_held.copy()
                sc[[order[f] for f in pos_h]] = s_pos
                y = y_all[hf]

                rec = dict(train_day=day, test_day=day, test_type="same day, held-out hours",
                           model_attack=kind, seed=seed, noa=a.noa, train_hours=" ".join(map(str, hours)),
                           n_frames=int(hf.size), prevalence=float(y.mean()))
                rec.update(metrics(y, sc))
                alarm = sc >= 0.5
                negmask = ~y.astype(bool)
                rec.update(alarms=int((alarm & negmask).sum()),
                           alarms_filled=int((alarm & negmask & flags["filled"][hf]).sum()),
                           alarms_transient=int((alarm & negmask & flags["transient"][hf]).sum()),
                           alarms_spike=int((alarm & negmask & flags["spike"][hf]).sum()))
                for thr in THRS:
                    mm = metrics(y, sc, thr=thr)
                    rec[f"MCC@{thr}"] = mm["MCC"]
                    rec[f"TPR@{thr}"] = mm["TPR"]
                    rec[f"TNR@{thr}"] = mm["TNR"]
                    rec[f"alarms@{thr}"] = int(((sc >= thr) & negmask).sum())
                rows.append(rec)
                print(f"{tag}: MCC {rec['MCC']:.3f} TPR {rec['TPR']*100:.1f} TNR {rec['TNR']*100:.2f} "
                      f"ROC_AUC {rec['ROC_AUC']:.4f} alarms {rec['alarms']}", flush=True)
                del m
                gc.collect(); torch.cuda.empty_cache()
        del X, base, att
        gc.collect()
        print(f"-- {day} done in {time.time()-t0:.0f}s", flush=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump(dict(config=a.config, seeds=seeds, attacks=kinds, noa=a.noa, train_days=train_days,
                   target=target, norm=a.norm, models=a.big,
                   thresholds=list(THRS), finished=datetime.datetime.now().isoformat()),
              open(os.path.join(a.res, "meta.json"), "w"), indent=1)
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
