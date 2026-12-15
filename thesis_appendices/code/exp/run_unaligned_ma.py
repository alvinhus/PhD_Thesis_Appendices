"""E18: Mirroring that is not aligned with the frame grid.

The Mirroring generator of the earlier chapters writes the reversed first half of a one-second
frame over its second half, so every attacked window coincides with exactly one frame of the
detector. An attacker who does not know where the detector's frame boundaries lie would not
manage that. attacks.mirror(align=False) places the same 50-row reversal at any row of the hour,
so the mirrored window straddles two frames.

This script trains and tests every frame-level detector of the chapter on both versions, on one
day, so that four combinations are measured for each learned detector:

    trained aligned   -> tested aligned     (the published setting)
    trained aligned   -> tested unaligned   (an attacker who steps off the grid)
    trained unaligned -> tested unaligned   (can the detector learn the harder version?)
    trained unaligned -> tested aligned

Detectors: MA-CNN (as documented), gradient-boosted trees on the frame features of E2, the exact
mirror rule of E2, and a sliding mirror rule added here, which flags a frame when some row of it
is the centre of a palindrome of at least L rows in every measurement channel of one PMU
(L = 25 is the exact rule when the centre is row 25).

Run: KERAS_BACKEND=torch EPFL_PROCESSED=... ~/.venvs/epfl-pmu/bin/python -I run_unaligned_ma.py
"""
import argparse
import csv
import datetime
import gc
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402
from run_baselines import frame_features, longest_run, metrics, permute_hours_inplace, rules  # noqa: E402
from run_e1 import build_model, predict, _gc_callback  # noqa: E402

TR_ROWS = 6 * attacks.HOUR_ROWS
TR_FR = TR_ROWS // ed.FPS


def sliding_mirror(raw_fr, P, F, meas, lengths=(5, 10, 25)):
    """raw_fr: [n, 50, P*F] unstandardized. Flag a frame when some centre c gives
    x[c + j] == x[c - 1 - j] for j < L in every measurement channel of one PMU."""
    n, T = raw_fr.shape[0], raw_fr.shape[1]
    g = raw_fr.reshape(n, T, P, F)[:, :, :, meas]
    Lmax = max(lengths)
    out = {f"mirror_slide_{L}": np.zeros(n, bool) for L in lengths}
    for c in range(1, T):
        L = min(c, T - c, Lmax)
        if L < min(lengths):
            continue
        a = g[:, c:c + L]                      # rows c .. c+L-1
        b = g[:, c - 1:c - 1 - L:-1] if c - 1 - L >= 0 else g[:, c - 1::-1][:, :L]
        eqdepth = np.cumprod((a == b).all(axis=3), axis=1)   # [n, L, P] prefix of equal rows
        for Lq in lengths:
            if Lq <= L:
                out[f"mirror_slide_{Lq}"] |= eqdepth[:, Lq - 1].astype(bool).any(axis=1)
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2019-03-15")
    ap.add_argument("--pmus", default="1,2,3,4,5,6,10")
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--max-epochs", type=int, default=35)
    ap.add_argument("--res", default=os.path.join(HERE, "..", "..", "results", "E18_unaligned_ma"))
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    import keras
    import torch
    GcEveryEpoch = _gc_callback()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    pids = [int(p) for p in a.pmus.split(",")]
    k = pids.index(a.target)
    os.makedirs(a.res, exist_ok=True)
    out_csv = os.path.join(os.path.abspath(a.res), "runs.csv")
    log = open(os.path.join(a.res, "log.txt"), "a", buffering=1)

    def say(*m):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m)
        print(line, flush=True)
        log.write(line + "\n")

    X, present, infos = ed.load_day(a.date, pids, ed.FEATURES)
    P, F = X.shape[1], X.shape[2]
    meas = [i for i, f in enumerate(ed.FEATURES) if f != "latency"]
    base = X.reshape(ed.ROWS_PER_DAY, P * F)
    tc = slice(k * F, (k + 1) * F)
    cur = np.arange(24)
    say(f"loaded {a.date}: {base.shape} PMUs {pids} target {a.target}")

    for seed in seeds:
        want = attacks.seed_for(seed, "hours").permutation(24)
        rel = np.argsort(cur)[want]
        permute_hours_inplace(base.reshape(24, -1), rel)
        cur = want
        hours_txt = " ".join(map(str, sorted(want[:6].tolist())))

        days, ys = {}, {}
        for al in (True, False):
            xa, lab, _ = attacks.mirror(X[:, k, :], a.noa,
                                        attacks.seed_for(seed, "ma", a.noa, "attack", "align" if al else "free"),
                                        align=al)
            d = base.copy()
            d[:, tc] = xa
            days[al], ys[al] = d, ed.frame_labels(lab)
            del xa, lab
        say(f"seed {seed}: hours {hours_txt}; positives aligned {int(ys[True][TR_FR:].sum())}, "
            f"unaligned {int(ys[False][TR_FR:].sum())} of {ys[True].size - TR_FR} test frames")

        rows = []
        # ---- rules (no training): both test sets
        for al in (True, False):
            fr_raw = ed.frames(days[al])[..., 0]
            sc = None
            for c0 in range(TR_FR, ys[al].size, 8192):
                chunk = fr_raw[c0:c0 + 8192]
                r = rules(chunk, P, F, meas)
                r.update(sliding_mirror(chunk, P, F, meas))
                if sc is None:
                    sc = {m_: np.empty(ys[al].size - TR_FR, np.float32) for m_ in r}
                for m_, v in r.items():
                    sc[m_][c0 - TR_FR:c0 - TR_FR + chunk.shape[0]] = v
            for m_, s_ in sc.items():
                if m_.startswith("freeze"):
                    continue
                rows.append(dict(method=m_, train_align="n/a", test_align=al, fit_s=0.0,
                                 **metrics(ys[al][TR_FR:], s_)))
            del fr_raw, sc
            gc.collect()

        # ---- learned detectors: train on one version, test on both
        for tr_al in (True, False):
            dtr = days[tr_al]
            mu = dtr[:TR_ROWS].mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = dtr[:TR_ROWS].std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
            sd[sd == 0] = 1
            ytr = ys[tr_al][:TR_FR].astype(np.float32)

            def feats_of(day, fr0, fr1):
                """Standardised per-frame features of frames [fr0, fr1) of `day`."""
                fr_raw = ed.frames(day)[..., 0]
                out = None
                for c0 in range(fr0, fr1, 4096):
                    zc = (fr_raw[c0:min(c0 + 4096, fr1)] - mu) / sd
                    fc = frame_features(zc, P, F)
                    if out is None:
                        out = np.empty((fr1 - fr0, fc.shape[1]), np.float32)
                    out[c0 - fr0:c0 - fr0 + fc.shape[0]] = fc
                return out

            t1 = time.time()
            ftr = feats_of(dtr, 0, TR_FR)
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                                 early_stopping=True, validation_fraction=0.2, random_state=seed)
            clf.fit(ftr, ytr)
            fit_hgb = round(time.time() - t1, 1)
            del ftr
            for te_al in (True, False):
                fte = feats_of(days[te_al], TR_FR, ys[te_al].size)
                s_ = clf.predict_proba(fte)[:, 1].astype(np.float32)
                rows.append(dict(method="hgb", train_align=tr_al, test_align=te_al, fit_s=fit_hgb,
                                 **metrics(ys[te_al][TR_FR:], s_)))
                del fte, s_
            del clf
            gc.collect()

            # MA-CNN, exactly the protocol of run_e1 for MA
            ids = attacks.seed_for(seed, "ma", a.noa, "val", "align" if tr_al else "free").permutation(TR_FR)
            is_val = np.zeros(TR_FR, bool)
            is_val[ids[: int(round(TR_FR * 0.2))]] = True
            z = (dtr[:TR_ROWS] - mu) / sd
            fr = ed.frames(z)
            xs, yss, xv, yv = fr[~is_val], ytr[~is_val], fr[is_val], ytr[is_val]
            n1 = float(yss.sum())
            cw = {0: yss.size / (2 * (yss.size - n1)), 1: yss.size / (2 * n1)}
            keras.utils.set_random_seed(
                int(attacks.seed_for(seed, "ma", a.noa, "init", "align" if tr_al else "free").integers(2**31)))
            m = build_model("ma", xs.shape[1:], 1)
            cb = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                  GcEveryEpoch()]
            t1 = time.time()
            h = m.fit(xs, yss, validation_data=(xv, yv), class_weight=cw, batch_size=512,
                      epochs=a.max_epochs, callbacks=cb, verbose=0)
            fit_cnn = round(time.time() - t1, 1)
            vl = list(h.history["val_loss"])
            best = float(min(vl))
            say(f"seed {seed} MA-CNN trained on {'aligned' if tr_al else 'unaligned'}: "
                f"{len(vl)} epochs, best val_loss {best:.4f}, {fit_cnn}s")
            del h, xs, yss, xv, yv, fr, z
            gc.collect()
            torch.cuda.empty_cache()
            for te_al in (True, False):
                dte = days[te_al]
                s_ = np.empty(ys[te_al].size - TR_FR, np.float32)
                for c0 in range(TR_FR, ys[te_al].size, 4096):
                    n_fr = min(4096, ys[te_al].size - c0)
                    chunk = (dte[c0 * ed.FPS:(c0 + n_fr) * ed.FPS] - mu) / sd
                    s_[c0 - TR_FR:c0 - TR_FR + n_fr] = predict(m, ed.frames(chunk), bs=128)
                rows.append(dict(method="ma_cnn", train_align=tr_al, test_align=te_al, fit_s=fit_cnn,
                                 epochs_run=len(vl), best_val_loss=best, failed=bool(best > 0.6),
                                 **metrics(ys[te_al][TR_FR:], s_)))
                del s_
            del m
            gc.collect()
            torch.cuda.empty_cache()

        for r in rows:
            r.update(date=a.date, seed=seed, attack="ma", noa=a.noa, target=a.target,
                     train_hours=hours_txt)
        new = not os.path.exists(out_csv)
        cols = sorted({c for r in rows for c in r})
        with open(out_csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)
        say(f"seed {seed}: wrote {len(rows)} rows to {out_csv}")
        del days, ys
        gc.collect()
    say("E18 finished")


if __name__ == "__main__":
    main()
