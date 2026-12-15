"""E3 at a threshold calibrated on the training day.

Every number of E3/E7 uses a fixed 0.5 threshold, so "3,948 false alarms per day" and most of the
cross-day MCC loss are properties of that threshold rather than of the ranking the network learns
(its ROC area falls only from 0.965 to 0.957). The operational form of the
question is this: set the threshold on the *training* day to a false-alarm budget an operator would accept,
then carry that threshold, unchanged, to the other days.

Nothing is retrained. The saved E3 weights and normalization statistics are loaded as they are.

Pass 1 calibrates. For each model it scores the 64,800 authentic frames of the 18 hours it did not
train on and takes the (1 - b) quantile for each budget b, so that on its own training day the model
would raise about b * 86,400 false alarms per day.

Pass 2 tests. For each other clean day it scores all 86,400 authentic frames and the attacked frames
of the same attack and density, assembles the score vector exactly as run_crossday.py does, and
records TPR, TNR, MCC and the alarm count at 0.5 and at each calibrated threshold. The score vectors
are saved so that no further threshold question needs a run.

Run: KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python run_threshold_e3.py --seeds 0-2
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
from run_e1 import build_model, metrics  # noqa: E402
from run_crossday import score_frames, keep_positive, frame_flags  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FR_HOUR = H // ed.FPS
FR_DAY = ed.ROWS_PER_DAY // ed.FPS
# false alarms per day of 86,400 frames that the threshold is set to allow on the training day
BUDGETS = (864, 86, 9)


def held_frames(seed):
    """The frames of the 18 hours this seed's model did not train on."""
    hours = sorted(attacks.seed_for(seed, "hours").permutation(24)[:6].tolist())
    held = [h for h in range(24) if h not in hours]
    hf = np.concatenate([np.arange(h * FR_HOUR, (h + 1) * FR_HOUR) for h in held])
    hf.sort()
    return hours, hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C7")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--train-days", default=None)
    ap.add_argument("--test-days", default=None)
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E20_calibrated"))
    ap.add_argument("--big", default=os.environ.get("EPFL_BIG", "/data/AH-PMU-Data/EPFL-PMU/experiments")
                    + "/E3E7E8")
    ap.add_argument("--scores", default=None, help="where to write the score vectors; default --big/scores_attacked")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))

    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    cfg = dl["configs"][a.config]
    pids = cfg["pmus"]
    k = pids.index(cfg["target"])
    train_days = (a.train_days.split(",") if a.train_days
                  else dl["experiments"]["E6"]["per_config"][a.config])
    test_days = a.test_days.split(",") if a.test_days else cfg["clean_days"]
    kinds = a.attacks.split(",")
    sdir = a.scores or os.path.join(a.big, "scores_attacked")
    os.makedirs(a.res, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    transients = pd.read_csv(os.path.join(ROOT, "data_inventory", "network_transients.csv"))

    import keras  # noqa: F401
    import torch
    P, F = len(pids), len(ed.FEATURES)
    templates = {kind: build_model(kind, (ed.FPS, P * F, 1), 1) for kind in kinds}

    def say(*m):
        print(f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m), flush=True)

    def load_model(tag, kind):
        wf = os.path.join(a.big, "models", tag + ".weights.h5")
        nf = os.path.join(a.big, "models", tag + "_norm.npz")
        if not (os.path.exists(wf) and os.path.exists(nf)):
            return None
        m = templates[kind]
        m.load_weights(wf)
        nz = np.load(nf)
        return m, nz["mu"].astype(np.float32), nz["sd"].astype(np.float32)

    # ---------------- pass 1: calibrate on each model's own training day ----------------
    cal_csv = os.path.join(a.res, "thresholds.csv")
    if os.path.exists(cal_csv):
        cal = {(r["train_day"], r["model_attack"], r["seed"]): r
               for r in pd.read_csv(cal_csv).to_dict("records")}
        say(f"reusing {len(cal)} calibrated thresholds")
    else:
        cal = {}
        for day in train_days:
            t0 = time.time()
            X, _, _ = ed.load_day(day, pids)
            base = X.reshape(ed.ROWS_PER_DAY, P * F)
            for kind in kinds:
                for seed in seeds:
                    tag = f"{day}_{kind}_s{seed}"
                    got = load_model(tag, kind)
                    if got is None:
                        say(f"missing model {tag}")
                        continue
                    m, mu, sd = got
                    hours, hf = held_frames(seed)
                    s = score_frames(m, mu, sd, base, hf)
                    np.save(os.path.join(sdir, f"{tag}__{day}_heldout_auth.npy"), s.astype(np.float32))
                    rec = dict(train_day=day, model_attack=kind, seed=seed,
                               train_hours=" ".join(map(str, hours)), n_frames=int(s.size))
                    for b in BUDGETS:
                        q = 1.0 - b / FR_DAY
                        thr = float(np.quantile(s, q))
                        rec[f"thr@{b}"] = thr
                        rec[f"ownalarms@{b}"] = int((s >= thr).sum())
                    rec["ownalarms@0.5"] = int((s >= 0.5).sum())
                    cal[(day, kind, seed)] = rec
                    say(f"calibrated {tag}: own-day alarms at 0.5 {rec['ownalarms@0.5']}; "
                        + ", ".join(f"b={b} thr {rec[f'thr@{b}']:.4f}" for b in BUDGETS))
                    gc.collect(); torch.cuda.empty_cache()
            del X, base
            gc.collect()
            say(f"-- calibration of {day} in {time.time()-t0:.0f}s")
        with open(cal_csv, "w", newline="") as fh:
            rows = list(cal.values())
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        say("wrote", cal_csv)

    # ---------------- pass 2: the other clean days at those thresholds ----------------
    out_csv = os.path.join(a.res, "calibrated_runs.csv")
    done = set(pd.read_csv(out_csv)["test_day"]) if os.path.exists(out_csv) \
        and os.path.getsize(out_csv) > 0 else set()
    for t in test_days:
        if t in done:
            continue
        t0 = time.time()
        X, present, _ = ed.load_day(t, pids)
        base = X.reshape(ed.ROWS_PER_DAY, P * F)
        flags = frame_flags(X, present, t, transients)
        allf = np.arange(FR_DAY)
        att = {}
        for kind in kinds:
            for seed in seeds:
                fn = attacks.mirror if kind == "ma" else attacks.rlv
                xa, lab, _ = fn(X[:, k, :], a.noa,
                                attacks.seed_for(seed, kind, a.noa, "attack", "test", t))
                att[(kind, seed)] = keep_positive(xa, lab)
                del xa
        rows = []
        for (day, kind, seed), rec in sorted(cal.items()):
            if day == t:
                continue
            got = load_model(f"{day}_{kind}_s{seed}", kind)
            if got is None:
                continue
            m, mu, sd = got
            s_auth = score_frames(m, mu, sd, base, allf)
            y, pos, xa_rows = att[(kind, seed)]
            s_pos = score_frames(m, mu, sd, base, pos, xa_rows, k, F)
            sc = s_auth.copy()
            sc[pos] = s_pos
            np.save(os.path.join(sdir, f"{day}_{kind}_s{seed}__{t}_attacked.npy"), sc.astype(np.float16))
            neg = ~y.astype(bool)
            gap = (pd.Timestamp(t) - pd.Timestamp(day)).days
            base_rec = dict(train_day=day, test_day=t, gap_days=gap, model_attack=kind, seed=seed,
                            noa=a.noa, prevalence=float(y.mean()))
            for name, thr in [("0.5", 0.5)] + [(f"b{b}", rec[f"thr@{b}"]) for b in BUDGETS]:
                mm = metrics(y, sc, thr=float(thr))
                al = (sc >= thr) & neg
                rows.append(dict(base_rec, threshold_name=name, threshold=float(thr),
                                 **mm,
                                 alarms=int(al.sum()),
                                 alarms_filled=int((al & flags["filled"]).sum()),
                                 alarms_transient=int((al & flags["transient"]).sum()),
                                 alarms_spike=int((al & flags["spike"]).sum())))
            gc.collect(); torch.cuda.empty_cache()
        if rows:
            new = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)
            d = pd.DataFrame(rows)
            say(f"tested {t}: {len(rows)} rows in {time.time()-t0:.0f}s; "
                + "; ".join(f"{n}: MCC {g.MCC.mean():.3f} TPR {100*g.TPR.mean():.1f} "
                            f"alarms {g.alarms.mean():.0f}"
                            for n, g in d.groupby("threshold_name", sort=False)))
        del X, base, att
        gc.collect()
    json.dump(dict(config=a.config, seeds=seeds, attacks=kinds, noa=a.noa, budgets=list(BUDGETS),
                   train_days=train_days, test_days=test_days, models=a.big,
                   finished=datetime.datetime.now().isoformat()),
              open(os.path.join(a.res, "meta.json"), "w"), indent=1)
    say("calibrated run finished")


if __name__ == "__main__":
    main()
