"""E19: the positive control that E8 lacks -- is replay detectable at all when a detector is
trained on it?

E8 tested the E3 models, trained on RLV or Mirroring, on replay of the previous day and found
chance-level scores. That result has two readings which E8 cannot separate: the detectors have
learned a signature and do not generalize, or replay as built leaves no detectable trace in the
data at all. This experiment trains on replay and measures which it is.

Protocol (the E1b protocol of every experiment after E1):
  * train on the seed's six random hours of one day, with the target PMU's rows replaced, in
    seeded 50-row runs at --noa rows per hour, by the rows of the *same hour of the previous day*
    (exactly the attack of E8, built with attacks.replay and a donor day);
  * two detectors: the RLV CNN architecture of the main experiments, and the gradient-boosted trees on the
    nine per-frame features of E2. The trees are trained in four variants, so that a positive
    result can be attributed: all features; without the reporting latency (which drifts between
    days and could give replay away without any physical inconsistency); the cross-PMU feature
    alone (the deviation of each channel from the median over the PMUs, which is what ought to
    reveal a PMU reporting another day); and the eight per-channel features without it;
  * test on the 18 held-out hours of the training day and on every other day of --test-days,
    attacked with a different seed, plus the authentic frames of those days for the negatives.

Run: KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python -I run_replay_control.py --seeds 0-2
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
from run_e1 import build_model, metrics, _gc_callback  # noqa: E402
from run_crossday import score_frames, train_rows  # noqa: E402
from run_crossday_baselines import assemble, day_parts, feat_cols, inter_feature  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FR_DAY = ed.ROWS_PER_DAY // ed.FPS
FR_HOUR = H // ed.FPS


def prev_day(d):
    return (pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def variants(P, F):
    """Column sets of the feature matrix: 9 blocks of P*F columns, block 8 the cross-PMU one."""
    allch = list(range(F))
    nolat = [i for i, f in enumerate(ed.FEATURES) if f != "latency"]
    full = feat_cols(P, F, allch)
    return {"gbt": full,
            "gbt_nolat": feat_cols(P, F, nolat),
            "gbt_inter": full[full >= 8 * P * F],
            "gbt_nointer": full[full < 8 * P * F]}


def replay_rows(tr, dtr, k, F, noa, rng):
    """Replace the target PMU's rows of `tr` by those of `dtr` (same hours, previous day)."""
    x = tr[:, k * F:(k + 1) * F].copy()
    xa, lab, _ = attacks.replay(x, noa, rng, donor=dtr[:, k * F:(k + 1) * F])
    tr[:, k * F:(k + 1) * F] = xa
    return tr, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C7")
    ap.add_argument("--train-day", default="2019-03-18")
    ap.add_argument("--test-days", default="2019-03-18,2019-04-01,2019-04-16")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E19_replay_control"))
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    cfg = dl["configs"][a.config]
    pids = cfg["pmus"]
    target = a.target if a.target is not None else cfg["target"]
    k = pids.index(target)
    test_days = a.test_days.split(",")
    os.makedirs(a.res, exist_ok=True)

    import keras
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    GcEveryEpoch = _gc_callback()

    def say(*m):
        print(f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m), flush=True)

    json.dump(dict(config=a.config, pmus=pids, target=target, seeds=seeds, noa=a.noa,
                   train_day=a.train_day, donor=prev_day(a.train_day), test_days=test_days,
                   protocol="E1b random 6 h, replay from the same hour of the previous day",
                   started=datetime.datetime.now().isoformat()),
              open(os.path.join(a.res, f"meta_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)

    # ---------------- phase A: train on replay ----------------
    X, _, _ = ed.load_day(a.train_day, pids)
    P, F = X.shape[1], X.shape[2]
    Xp, _, _ = ed.load_day(prev_day(a.train_day), pids)
    cnn, gbt, hours_by_seed = {}, {}, {}
    tinfo = []
    for seed in seeds:
        t1 = time.time()
        tr, hours = train_rows(X, seed)
        dtr = np.concatenate([Xp[h * H:(h + 1) * H] for h in hours]).reshape(6 * H, P * F)
        tr, lab = replay_rows(tr, dtr, k, F, a.noa,
                              attacks.seed_for(seed, "replay", a.noa, "attack", "train", a.train_day))
        del dtr
        hours_by_seed[seed] = hours
        y = ed.frame_labels(lab).astype(np.float32)

        # --- gradient-boosted trees, on the unstandardized frames (as in E2/E3)
        mu_g = tr.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd_g = tr.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
        sd_g[sd_g == 0] = 1
        fr_raw = ed.frames(tr)[..., 0]
        feats = assemble(day_parts(fr_raw), inter_feature(fr_raw, mu_g, sd_g, P, F), sd_g)
        gbt[seed] = dict(mu=mu_g, sd=sd_g, clf={})
        niter = {}
        for vname, cols in variants(P, F).items():
            t3 = time.time()
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                                 early_stopping=True, validation_fraction=0.2, random_state=seed)
            clf.fit(feats[:, cols], y.astype(np.uint8))
            gbt[seed]["clf"][vname] = (clf, cols)
            niter[vname] = int(clf.n_iter_)
            say(f"trained {vname} s{seed}: {clf.n_iter_} iterations, {time.time() - t3:.0f}s")
        del feats, fr_raw

        # --- CNN, on the standardized frames (as in run_crossday.train_one)
        t2 = time.time()
        ids = attacks.seed_for(seed, "replay", a.noa, "val", a.train_day).permutation(y.size)
        is_val = np.zeros(y.size, bool)
        is_val[ids[: int(round(y.size * 0.2))]] = True
        rows_sub = np.repeat(~is_val, ed.FPS)
        mu = tr[rows_sub].mean(axis=0, dtype=np.float64)
        sd = tr[rows_sub].std(axis=0, ddof=1, dtype=np.float64)
        sd[sd == 0] = 1.0
        tr -= mu.astype(np.float32)
        tr /= sd.astype(np.float32)
        fr = ed.frames(tr)
        xs, ys, xv, yv = fr[~is_val], y[~is_val], fr[is_val], y[is_val]
        del tr, fr, rows_sub
        n1 = float(ys.sum())
        cw = {0: ys.size / (2 * (ys.size - n1)), 1: ys.size / (2 * n1)}
        keras.utils.set_random_seed(int(attacks.seed_for(seed, "replay", a.noa, "init", a.train_day)
                                        .integers(2 ** 31)))
        m = build_model("rlv", xs.shape[1:], 1)
        cb = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
              keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
              GcEveryEpoch()]
        h = m.fit(xs, ys, validation_data=(xv, yv), class_weight=cw, batch_size=512,
                  epochs=a.max_epochs, callbacks=cb, verbose=0)
        vl = list(h.history["val_loss"])
        cnn[seed] = (m.get_weights(), mu.astype(np.float32), sd.astype(np.float32))
        tinfo.append(dict(train_day=a.train_day, donor=prev_day(a.train_day), attack="replay", seed=seed,
                          train_hours=" ".join(map(str, sorted(hours.tolist()))), epochs_run=len(vl),
                          best_epoch=int(np.argmin(vl)) + 1, best_val_loss=float(min(vl)),
                          failed=bool(min(vl) > 0.6),
                          **{f"n_iter_{v}": n for v, n in niter.items()},
                          train_s=round(time.time() - t2, 1)))
        say(f"trained cnn s{seed}: {len(vl)} epochs, best val_loss {min(vl):.4f}"
            f"{' FAILED' if min(vl) > 0.6 else ''}, {time.time() - t2:.0f}s")
        del m, h, xs, ys, xv, yv
        keras.backend.clear_session(); gc.collect(); torch.cuda.empty_cache()
    del X, Xp
    gc.collect()
    pd.DataFrame(tinfo).to_csv(os.path.join(a.res, "training.csv"), index=False)

    # ---------------- phase B: test ----------------
    template = build_model("rlv", (ed.FPS, P * F, 1), 1)
    out_csv = os.path.join(a.res, "runs.csv")
    rows_out = []
    for t in test_days:
        t0 = time.time()
        X, _, _ = ed.load_day(t, pids)
        Xd, _, _ = ed.load_day(prev_day(t), pids)
        donor = Xd[:, k, :].copy()
        del Xd
        base = X.reshape(ed.ROWS_PER_DAY, P * F)
        fr_all = ed.frames(base)[..., 0]
        parts_auth = day_parts(fr_all)
        for seed in seeds:
            # the held-out frames: on the training day, the 18 hours not used for training
            if t == a.train_day:
                keep_fr = ~np.isin(np.arange(FR_DAY) // FR_HOUR, hours_by_seed[seed])
            else:
                keep_fr = np.ones(FR_DAY, bool)
            xa, lab, _ = attacks.replay(X[:, k, :], a.noa,
                                        attacks.seed_for(seed, "replay", a.noa, "attack", "test", t),
                                        donor=donor)
            y = ed.frame_labels(lab).astype(bool)
            pos = np.flatnonzero(y & keep_fr)
            rws = (pos[:, None] * ed.FPS + np.arange(ed.FPS)[None, :]).ravel()
            frp = base[rws].copy()
            frp[:, k * F:(k + 1) * F] = xa[rws]
            frp = frp.reshape(pos.size, ed.FPS, P * F)
            yk = y[keep_fr]
            # --- CNN
            wts, mu, sd = cnn[seed]
            template.set_weights(wts)
            s_auth = score_frames(template, mu, sd, base, np.arange(FR_DAY))
            s_pos = score_frames(template, mu, sd, base, pos, xa[rws], k, F)
            sc = s_auth.copy()
            sc[pos] = s_pos
            rows_out.append(dict(train_day=a.train_day, test_day=t, seed=seed, method="cnn",
                                 noa=a.noa, n_frames=int(keep_fr.sum()), prevalence=float(yk.mean()),
                                 **metrics(yk, sc[keep_fr]),
                                 alarms=int((s_auth[keep_fr] >= 0.5).sum())))
            # --- gradient-boosted trees
            md = gbt[seed]
            Xa = assemble(parts_auth, inter_feature(fr_all, md["mu"], md["sd"], P, F), md["sd"])
            Xp_ = assemble(day_parts(frp), inter_feature(frp, md["mu"], md["sd"], P, F), md["sd"])
            for vname, (clf, cols) in md["clf"].items():
                g_auth = clf.predict_proba(Xa[:, cols])[:, 1]
                g_pos = clf.predict_proba(Xp_[:, cols])[:, 1]
                gsc = g_auth.copy()
                gsc[pos] = g_pos
                rows_out.append(dict(train_day=a.train_day, test_day=t, seed=seed, method=vname,
                                     noa=a.noa, n_frames=int(keep_fr.sum()), prevalence=float(yk.mean()),
                                     **metrics(yk, gsc[keep_fr]),
                                     alarms=int((g_auth[keep_fr] >= 0.5).sum())))
            del Xa, Xp_, frp, xa, lab
            gc.collect()
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
        say(f"tested {t}: {time.time() - t0:.0f}s")
        del X, base, fr_all, parts_auth, donor
        gc.collect(); torch.cuda.empty_cache()
    d = pd.DataFrame(rows_out)
    say("\n" + d.groupby(["method", "test_day"])[["TPR", "TNR", "MCC", "ROC_AUC"]].mean().to_string())
    say("done")


if __name__ == "__main__":
    main()
