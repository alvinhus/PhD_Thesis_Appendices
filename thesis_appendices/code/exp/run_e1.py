"""E1: reproduce the thesis / Telfor 2025 frame-CNN results on 15 March 2019 with 10 seeds.

Protocol as in Code/RLVTrainTest.py and Code/MirrorTrainTest.py (chapter 3):
  * 7 PMUs (1-6, 10) x 9 variables, PMU 1 compromised, 1 s frames of 50 x 63;
  * train on hours 0-6, test on hours 6-24 of the same day;
  * validation = a random 20 % of the training frames; z-score statistics from the other 80 %;
  * balanced class weights, Adam 1e-3, batch 512, ReduceLROnPlateau(0.5, 5), EarlyStopping(10,
    best weights), at most 50 epochs (RLV-CNN) or 35 (MA-CNN), threshold 0.5.
Each (attack, seed, training NOA) model is tested on every NOA of the grid, which covers the
thesis' matched and mismatched pairs. A seed fixes attack placement, the validation split and
the network initialisation. Keras 3 runs on the PyTorch backend (no TensorFlow for Python 3.14).

Run:  KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python run_e1.py --seeds 0-9
"""
import argparse
import datetime
import gc
import hashlib
import json
import os
import platform
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402

NOA = {"rlv": [9000, 12000, 15000, 18000, 21000, 24000], "ma": [9000, 15000, 18000, 21000, 24000]}
EPOCHS = {"rlv": 50, "ma": 35}
TRAIN_H, HOUR = 6, attacks.HOUR_ROWS
TR = TRAIN_H * HOUR


def _gc_callback():
    import keras

    class GcEveryEpoch(keras.callbacks.Callback):
        """Keras 3 + torch with class_weight keeps ~0.27 GB of GPU tensors per epoch alive in a reference
        cycle (measured on 2026-11-22); collecting at each epoch end keeps memory flat."""
        def on_epoch_end(self, epoch, logs=None):
            gc.collect()

    return GcEveryEpoch


def build_model(kind, shape, accum=1):
    import keras
    m = keras.Sequential([keras.Input(shape), keras.layers.Conv2D(128, (3, 3), activation="relu"),
                          keras.layers.MaxPooling2D((2, 2))])
    if kind == "ma":
        m.add(keras.layers.Conv2D(32, (3, 3), activation="relu"))
        m.add(keras.layers.MaxPooling2D((2, 2)))
        m.add(keras.layers.Flatten())
        m.add(keras.layers.Dense(128, activation="relu"))
    else:
        m.add(keras.layers.Flatten())
        m.add(keras.layers.Dropout(0.5))
    m.add(keras.layers.Dense(1, activation="sigmoid"))
    # accum > 1: effective batch 512 as accum half-batches whose gradients Keras averages before each
    # Adam step (needed on a 10 GB card shared with the desktop; no batch-norm, so the update is the same)
    m.compile(loss="binary_crossentropy",
              optimizer=keras.optimizers.Adam(learning_rate=1e-3, gradient_accumulation_steps=accum if accum > 1 else None))
    return m


def metrics(y, score, thr=0.5):
    from sklearn.metrics import average_precision_score, roc_auc_score
    p = score >= thr
    y = y.astype(bool)
    TP = int((p & y).sum()); FP = int((p & ~y).sum()); TN = int((~p & ~y).sum()); FN = int((~p & y).sum())
    d = lambda a, b: a / b if b else float("nan")  # noqa: E731
    prec, tpr = d(TP, TP + FP), d(TP, TP + FN)
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return dict(TP=TP, FP=FP, TN=TN, FN=FN, TPR=tpr, TNR=d(TN, TN + FP), FPR=d(FP, FP + TN), FNR=d(FN, TP + FN),
                precision=prec, F1=d(2 * prec * tpr, prec + tpr) if TP else 0.0,
                MCC=(TP * TN - FP * FN) / den if den else 0.0,
                PR_AUC=float(average_precision_score(y, score)) if y.any() else float("nan"),
                ROC_AUC=float(roc_auc_score(y, score)) if 0 < y.sum() < y.size else float("nan"))


def permute_hours_inplace(A, order):
    """A: [24, n] view of a day (one row per hour). Afterwards A[i] holds the old A[order[i]]."""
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


def predict(m, x, bs=256):
    """Forward pass without Keras' predict loop (which keeps GPU memory alive between calls)."""
    import torch
    out = np.empty(len(x), np.float32)
    with torch.no_grad():
        for i in range(0, len(x), bs):
            t = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to("cuda" if torch.cuda.is_available() else "cpu")
            out[i:i + bs] = m(t, training=False).detach().cpu().numpy().ravel()
            del t
    return out


def attacked_block(X, k, kind, noa, seed, cols=None):
    fn = attacks.mirror if kind == "ma" else attacks.rlv
    rng = attacks.seed_for(seed, kind, noa, "attack")
    xa, lab, ev = fn(X[:, k, :], noa, rng, cols=cols)
    return xa, lab, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2019-03-15")
    ap.add_argument("--pmus", default="1,2,3,4,5,6,10")
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", default=None, help="override the NOA grid, e.g. 9000,24000")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch stays 512); doubled automatically on GPU OOM")
    ap.add_argument("--hours", choices=["chrono", "random", "frames"], default="chrono",
                    help="chrono: train on UTC hours 0-6 (thesis protocol); random: a seeded random 6 of the 24 "
                         "hours (same for every PMU), to test whether hour order explains the thesis numbers; "
                         "frames (E11): attacks are placed on the day in time order, then the 86,400 one-second "
                         "frames are shuffled with the seed and the first quarter (6 h worth) is used for training")
    ap.add_argument("--norm", choices=["train", "day", "frame"], default="train",
                    help="train: z-score with mean/SD of the sub-training rows (thesis and default); day (E11): "
                         "mean/SD of the whole attacked day, test hours included; frame (E11): each channel "
                         "standardized within each one-second frame")
    ap.add_argument("--features", default=",".join(ed.FEATURES),
                    help="input channels per PMU (E9: drop latency from the input)")
    ap.add_argument("--attack-cols", default=None,
                    help="channels the attacker manipulates (default: all input channels; E9: all but latency)")
    ap.add_argument("--const-cols", default="",
                    help="hold channels of given PMUs at their daily median, e.g. '1:vb_mag,vc_mag,vb_ang,vc_ang' "
                         "(E10: PMU 1's phase-B and phase-C channels, which do not measure a phase voltage in 2019); "
                         "several PMUs separated by ';'")
    ap.add_argument("--label", default="", help="free-text tag stored in every result row")
    ap.add_argument("--val", choices=["frames", "hour"], default="frames",
                    help="frames: a seeded random 20 %% of the training frames (default, as in the thesis code); "
                         "hour: the last of the six training hours (a contiguous block, 1/6 of the frames)")
    ap.add_argument("--prep", choices=["grid", "alvin", "alvincsv"], default="grid",
                    help="grid: rows aligned by time stamp (default); alvin: our emulation of the thesis CSV "
                         "construction (E1c); alvincsv (E13): the per-PMU CSVs written by the original "
                         "ConcatenatePMUdata.py, read from --csv-dir")
    ap.add_argument("--csv-dir", default=os.environ.get("EPFL_ALVIN_CSV", "/mnt/16TB/EPFL-PMU/alvin_published/csv/2019-MAR-15"))
    ap.add_argument("--zero-rows", choices=["keep", "ffill"], default="keep",
                    help="alvincsv only (E13b): ffill replaces each all-zero row of a PMU (PGP signature lines "
                         "read as NaN -> 0, and end-of-day padding) by that PMU's previous row")
    ap.add_argument("--stats-skip-zero", action="store_true",
                    help="E13c: compute the normalization mean/SD without rows in which any PMU is all zero")
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke tests only")
    ap.add_argument("--res", default=os.path.join(HERE, "..", "..", "results", "E1"))
    ap.add_argument("--big", default=os.environ.get("EPFL_E1_BIG", "/mnt/16TB/EPFL-PMU/experiments/E1"))
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    pids = [int(p) for p in a.pmus.split(",")]
    k = pids.index(a.target)
    res, big = os.path.abspath(a.res), a.big
    for d in (res, os.path.join(big, "models"), os.path.join(big, "scores"), os.path.join(big, "done")):
        os.makedirs(d, exist_ok=True)

    import keras
    import torch
    GcEveryEpoch = _gc_callback()
    log = open(os.path.join(big, "log.txt"), "a", buffering=1)

    def say(*m):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m)
        print(line, flush=True)
        log.write(line + "\n")

    t0 = time.time()
    features = a.features.split(",")
    acols = None if a.attack_cols is None else [features.index(c) for c in a.attack_cols.split(",")]
    if a.prep == "alvincsv":  # E13: the original per-PMU CSVs (9 channels each, their column order = FEATURES)
        import pandas as pd
        assert features == ed.FEATURES, "alvincsv supports the full channel set only"
        X = np.stack([pd.read_csv(os.path.join(a.csv_dir, f"PMUID{p:02d}.csv")).to_numpy(np.float32) for p in pids],
                     axis=1)
        present = np.ones(X.shape[:2], bool)
        infos = [dict(pid=p, padded_rows=-1, short_hours=-1, zero_rows=int((X[:, j, :] == 0).all(axis=1).sum()))
                 for j, p in enumerate(pids)]
        if a.zero_rows == "ffill":
            for j in range(X.shape[1]):
                zr = np.flatnonzero((X[:, j, :] == 0).all(axis=1))
                for r in zr:  # in order, so runs of zero rows take the last non-zero row
                    if r > 0:
                        X[r, j, :] = X[r - 1, j, :]
    else:
        loader = ed.load_day_alvin if a.prep == "alvin" else ed.load_day
        X, present, infos = loader(a.date, pids, features)
    for spec in filter(None, a.const_cols.split(";")):  # E10: neutralize channels that measure nothing
        pid, cols = spec.split(":")
        for c in cols.split(","):
            j, f = pids.index(int(pid)), features.index(c)
            X[:, j, f] = np.median(X[:, j, f])
    say(f"loaded {a.date} PMUs {pids} ({a.prep}) in {time.time() - t0:.0f}s:",
        "; ".join(f"PMU{i['pid']} " + (f"missing={i['missing_rows']} dup={i['duplicates']} nots={i['no_timestamp']}"
                                       if a.prep == "grid" else f"padded={i['padded_rows']} short_hours={i['short_hours']}")
                  for i in infos))
    F = X.shape[2]
    C = len(pids) * F
    base = X.reshape(ed.ROWS_PER_DAY, C)
    tc = slice(k * F, (k + 1) * F)
    present1 = present.all(axis=1)
    del present
    code_sha = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12]
                for f in ("run_e1.py", "attacks.py", "epfl_data.py")}
    meta = dict(date=a.date, pmus=pids, target=a.target, features=features, attack_cols=a.attack_cols,
                const_cols=a.const_cols,
                label=a.label, seeds=seeds, code_sha=code_sha,
                python=platform.python_version(), torch=torch.__version__, keras=keras.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", data=infos,
                frames_with_filled_rows=int((~present1).reshape(-1, ed.FPS).any(axis=1).sum()), hours=a.hours, norm=a.norm, val=a.val, batch=512, grad_accum_start=a.accum, started=datetime.datetime.now().isoformat())
    with open(os.path.join(res, f"meta_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    runs_csv = os.path.join(res, "runs.csv")
    cur = np.arange(24)
    NFR = ed.ROWS_PER_DAY // ed.FPS
    B, P1, fperm = base, present1, None

    def by_frame(A):
        """Rows of A (in day order) rearranged frame by frame in the seed's shuffled order (E11 frames)."""
        return A.reshape(NFR, ed.FPS, *A.shape[1:])[fperm].reshape(A.shape)

    def get_block(noa_, seed_):
        xa_, lab_, ev_ = attacked_block(X, k, kind, noa_, seed_, acols)
        if fperm is not None:
            xa_, lab_ = by_frame(xa_), by_frame(lab_)
        return xa_, lab_, ev_

    def frame_std(fr):
        """[n, 50, C] -> each channel standardized within each frame (0 where the frame SD is 0)."""
        m_ = fr.mean(axis=1, keepdims=True)
        s_ = fr.std(axis=1, keepdims=True)
        out = fr - m_
        np.divide(out, s_, out=out, where=s_ > 0)
        out[np.broadcast_to(s_ <= 0, out.shape)] = 0.0
        return out

    for seed in seeds:
        if a.hours == "frames":
            fperm = attacks.seed_for(seed, "frames").permutation(NFR)
            B, P1 = by_frame(base), by_frame(present1)
            say(f"seed {seed}: frames shuffled; training = first {TR // ed.FPS} of {NFR} shuffled frames")
        if a.hours == "random":  # reorder whole hours (all PMUs together); attacks are placed per hour slot
            want = attacks.seed_for(seed, "hours").permutation(24)
            rel = np.argsort(cur)[want]  # position of each wanted hour in the current layout
            permute_hours_inplace(base.reshape(24, -1), rel)
            permute_hours_inplace(present1.reshape(24, -1), rel)
            cur = want
            say(f"seed {seed}: training hours {sorted(cur[:TRAIN_H].tolist())}")
        test_filled = (~P1[TR:]).reshape(-1, ed.FPS).any(axis=1)
        for kind in a.attacks.split(","):
            grid = [int(x) for x in a.noa.split(",")] if a.noa else NOA[kind]
            marker = os.path.join(big, "done", f"{kind}_s{seed}_{'-'.join(map(str, grid))}.done")
            if os.path.exists(marker) and a.max_epochs is None:
                say("skip", os.path.basename(marker))
                continue
            rows = []
            for noa in grid:
                # ---- train one model on hours 0-6 attacked at this NOA ----
                xa, lab, ev = get_block(noa, seed)
                tr = B[:TR].copy()
                tr[:, tc] = xa[:TR]
                ytr = ed.frame_labels(lab[:TR]).astype(np.float32)
                if fperm is None:
                    n_ev_tr = int((ev[:, 0] < TR).sum())
                else:
                    n_ev_tr = int(np.isin(ev[:, 0] // ed.FPS, fperm[:TR // ed.FPS]).sum())
                if a.norm == "day":  # statistics of the whole attacked day (test hours included)
                    day_mu = B.mean(axis=0, dtype=np.float64)
                    day_sd = B.std(axis=0, ddof=1, dtype=np.float64)
                    day_mu[tc] = xa.mean(axis=0, dtype=np.float64)
                    day_sd[tc] = xa.std(axis=0, ddof=1, dtype=np.float64)
                del xa, lab, ev
                nfr = ytr.size
                ids = attacks.seed_for(seed, kind, noa, "val").permutation(nfr)
                is_val = np.zeros(nfr, bool)
                if a.val == "hour":  # validation = the whole last training hour (no frame shares an hour
                    is_val[(TRAIN_H - 1) * (HOUR // ed.FPS):] = True  # with a training frame)
                else:
                    is_val[ids[: int(round(nfr * 0.2))]] = True
                rows_sub = np.repeat(~is_val, ed.FPS)
                if a.norm == "day":
                    mu, sd = day_mu, day_sd
                elif a.norm == "frame":
                    mu, sd = np.zeros(C), np.ones(C)
                else:
                    rs = rows_sub
                    if a.stats_skip_zero:
                        zero_any = (tr.reshape(len(tr), len(pids), F) == 0).all(axis=2).any(axis=1)
                        rs = rows_sub & ~zero_any
                    mu = tr[rs].mean(axis=0, dtype=np.float64)
                    sd = tr[rs].std(axis=0, ddof=1, dtype=np.float64)
                sd[sd == 0] = 1.0
                tr -= mu.astype(np.float32)
                tr /= sd.astype(np.float32)
                fr = ed.frames(tr)
                if a.norm == "frame":
                    fr = frame_std(fr)
                xs, ys, xv, yv = fr[~is_val], ytr[~is_val], fr[is_val], ytr[is_val]
                del tr, fr, rows_sub
                n1 = float(ys.sum())
                cw = {0: ys.size / (2 * (ys.size - n1)), 1: ys.size / (2 * n1)}
                accum = a.accum
                while True:
                    keras.utils.set_random_seed(int(attacks.seed_for(seed, kind, noa, "init").integers(2**31)))
                    m = build_model(kind, xs.shape[1:], accum)
                    cb = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
                          keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                          GcEveryEpoch()]
                    t1 = time.time()
                    try:
                        h = m.fit(xs, ys, validation_data=(xv, yv), class_weight=cw, batch_size=512 // accum,
                                  epochs=a.max_epochs or EPOCHS[kind], callbacks=cb, verbose=0)
                        break
                    except torch.OutOfMemoryError:
                        del m, cb
                        keras.backend.clear_session(); gc.collect(); torch.cuda.empty_cache()
                        if accum >= 4:
                            raise
                        accum *= 2
                        say(f"  GPU out of memory: retrying {kind}_s{seed}_tr{noa} as {accum} x {512 // accum}")
                tt = time.time() - t1
                vl = list(h.history["val_loss"])
                del h
                gc.collect()
                torch.cuda.empty_cache()
                tag = f"{kind}_s{seed}_tr{noa}"
                m.save_weights(os.path.join(big, "models", tag + ".weights.h5"))
                np.savez(os.path.join(big, "models", tag + "_norm.npz"), mu=mu, sd=sd, is_val=is_val)
                tinfo = dict(epochs_run=len(vl), best_epoch=int(np.argmin(vl)) + 1, best_val_loss=float(min(vl)),
                             train_s=round(tt, 1), n_subtrain=int(ys.size), pos_subtrain=int(n1),
                             n_val=int(yv.size), n_events_train=n_ev_tr, grad_accum=accum)
                say(f"trained {tag}: {len(vl)} epochs (best {tinfo['best_epoch']}), val_loss {min(vl):.4f}, "
                    f"{tt:.0f}s, pos {int(n1)}/{ys.size}")
                del xs, ys, xv, yv
                mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32)
                # ---- test it on hours 6-24 at every NOA of the grid (same attacked day when matched) ----
                for noa_te in grid:
                    xa, lab, ev = get_block(noa_te, seed)
                    yte = ed.frame_labels(lab[TR:])
                    n_te = yte.size
                    sc = np.empty(n_te, np.float32)
                    for a0 in range(0, n_te, 4096):
                        a1 = min(n_te, a0 + 4096)
                        r0, r1 = TR + a0 * ed.FPS, TR + a1 * ed.FPS
                        chunk = B[r0:r1].copy()
                        chunk[:, tc] = xa[r0:r1]
                        chunk -= mu32
                        chunk /= sd32
                        frc = ed.frames(chunk)
                        if a.norm == "frame":
                            frc = frame_std(frc)
                        sc[a0:a1] = predict(m, frc)
                    del xa, lab, ev
                    gc.collect()
                    met = metrics(yte, sc)
                    np.save(os.path.join(big, "scores", f"{tag}_te{noa_te}.npy"), sc.astype(np.float16))
                    rows.append(dict(attack=kind, seed=seed, hours=a.hours, label=a.label + (f" norm={a.norm}" if a.norm != "train" else "") + (" val=hour" if a.val == "hour" else ""), date=a.date,
                                     target=a.target, n_features=len(features), attack_cols=a.attack_cols or "all",
                                     train_hours=" ".join(map(str, sorted(cur[:TRAIN_H].tolist()))), noa_train=noa, noa_test=noa_te, matched=noa == noa_te,
                                     n_test=int(n_te), pos_test=int(yte.sum()), prevalence=float(yte.mean()),
                                     fp_on_filled_frames=int(((sc >= 0.5) & ~yte.astype(bool) & test_filled).sum()),
                                     **tinfo, **met))
                    if noa == noa_te:
                        r = rows[-1]
                        say(f"  {kind} s{seed} NOA {noa}: TPR {r['TPR']:.4f} TNR {r['TNR']:.4f} "
                            f"F1 {r['F1']:.4f} MCC {r['MCC']:.4f} PR-AUC {r['PR_AUC']:.4f}")
                del m, cb
                keras.backend.clear_session()
                gc.collect()
                torch.cuda.empty_cache()
                say(f"  GPU memory after {tag}: {torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
                    f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved")
            import csv
            new = not os.path.exists(runs_csv)
            fields = list(rows[0])
            if not new:  # keep the existing header (a resumed run may come from a newer version of this script)
                with open(runs_csv) as fh:
                    fields = next(csv.reader(fh))
            with open(runs_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerows(rows)
            if a.max_epochs is None:
                open(marker, "w").write(datetime.datetime.now().isoformat())
    say(f"E1 finished in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
