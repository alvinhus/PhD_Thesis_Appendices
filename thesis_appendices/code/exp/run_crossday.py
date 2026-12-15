"""E3 (other days), E7 (false alarms on natural behavior) and E8 (unseen replay) in one pass.

Phase A trains one model per (training day, attack, seed) on six seeded random hours of the
training day (the E1b protocol), at one density, exactly as run_e1.py trains.
Phase B loads every test day once and, for every model whose training day differs:
  * scores all 86,400 frames of the authentic day            -> E7 alarms per day, by cause,
                                                                and the negatives of E3/E8;
  * scores the attacked frames of the day (same attack, same density, test seed)  -> E3;
  * on the replay days, scores frames replayed from the previous day                -> E8.
Frames are classified independently, so an authentic frame has the same score whether or not
other frames of the day are attacked; negatives are taken from the authentic pass.

Options for the sensitivity analyses of the cross-day result:
  --target PID      the compromised PMU (2.2b: is the decay specific to PMU 1, the unit whose
                    phase-B and phase-C channels measure no voltage?)
  --const-cols S    hold channels at their daily median on every day, train and test
                    (2.2a: the E10b treatment, applied across days)
  --norm frame      standardize each channel within each one-second frame instead of with the
                    training mean and SD (2.4: the E11 treatment, applied across days)
  --drop-cols S     leave the named channels out of the model input, train and test, same syntax
                    as --const-cols (2.2a: the honest form of the dead-channel treatment across
                    days. --const-cols holds a channel at the median *of each day*, so the held
                    value differs between days while the training SD of that channel is zero and
                    is replaced by 1; the test day then presents a large constant offset in that
                    channel and the detector saturates. Dropping the channel has no such artifact.)

Run: KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python run_crossday.py --seeds 0-2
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
from run_e1 import build_model, metrics, predict, _gc_callback  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FR_DAY = ed.ROWS_PER_DAY // ed.FPS


def frame_std(fr):
    """[n, 50, C] -> each channel standardized within each frame (0 where the frame SD is 0)."""
    m_ = fr.mean(axis=1, keepdims=True)
    s_ = fr.std(axis=1, keepdims=True)
    out = fr - m_
    np.divide(out, s_, out=out, where=s_ > 0)
    out[np.broadcast_to(s_ <= 0, out.shape)] = 0.0
    return out


def hold_const(X, pids, features, spec):
    """E10/E10b across days: hold the named channels of the named PMUs at their median for this day."""
    for part in filter(None, spec.split(";")):
        pid, cols = part.split(":")
        for c in cols.split(","):
            j, f = pids.index(int(pid)), features.index(c)
            X[:, j, f] = np.median(X[:, j, f])
    return X


def col_mask(pids, features, spec):
    """Boolean mask over the P * F input columns; False for every channel named in spec."""
    keep = np.ones(len(pids) * len(features), bool)
    for part in filter(None, spec.split(";")):
        pid, cols = part.split(":")
        for c in cols.split(","):
            keep[pids.index(int(pid)) * len(features) + features.index(c)] = False
    return keep


def train_rows(X, seed):
    """The seed's six random training hours of one day, as [6 * H, P * F] (a copy)."""
    hours = attacks.seed_for(seed, "hours").permutation(24)[:6]
    P, F = X.shape[1], X.shape[2]
    return np.concatenate([X[h * H:(h + 1) * H] for h in hours]).reshape(6 * H, P * F), hours


def train_one(tr, P, F, hours, k, kind, noa, seed, day, epochs, keras, torch, GcEveryEpoch, norm="train",
              keep=None):
    """tr: unattacked training rows [n_hours * H, P * F]; it is modified in place."""
    fn = attacks.mirror if kind == "ma" else attacks.rlv
    xa, lab, _ = fn(tr[:, k * F:(k + 1) * F].copy(), noa, attacks.seed_for(seed, kind, noa, "attack", "train", day))
    tr[:, k * F:(k + 1) * F] = xa
    y = ed.frame_labels(lab).astype(np.float32)
    ids = attacks.seed_for(seed, kind, noa, "val", day).permutation(y.size)
    is_val = np.zeros(y.size, bool)
    is_val[ids[: int(round(y.size * 0.2))]] = True
    rows_sub = np.repeat(~is_val, ed.FPS)
    if norm == "frame":            # E11 treatment: no global z-score; each frame standardized instead
        mu = np.zeros(tr.shape[1], np.float64)
        sd = np.ones(tr.shape[1], np.float64)
    else:
        mu = tr[rows_sub].mean(axis=0, dtype=np.float64)
        sd = tr[rows_sub].std(axis=0, ddof=1, dtype=np.float64)
        sd[sd == 0] = 1.0
        tr -= mu.astype(np.float32)
        tr /= sd.astype(np.float32)
    fr = ed.frames(tr)
    if norm == "frame":
        fr = frame_std(fr)
    if keep is not None:
        fr = np.ascontiguousarray(fr[:, :, keep])
    xs, ys, xv, yv = fr[~is_val], y[~is_val], fr[is_val], y[is_val]
    del tr, fr, rows_sub
    n1 = float(ys.sum())
    cw = {0: ys.size / (2 * (ys.size - n1)), 1: ys.size / (2 * n1)}
    keras.utils.set_random_seed(int(attacks.seed_for(seed, kind, noa, "init", day).integers(2**31)))
    m = build_model(kind, xs.shape[1:], 1)
    cb = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
          keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True), GcEveryEpoch()]
    h = m.fit(xs, ys, validation_data=(xv, yv), class_weight=cw, batch_size=512,
              epochs=epochs or (50 if kind == "rlv" else 35), callbacks=cb, verbose=0)
    vl = list(h.history["val_loss"])
    del h, xs, ys, xv, yv
    gc.collect()
    torch.cuda.empty_cache()
    info = dict(train_hours=" ".join(map(str, sorted(hours.tolist()))), epochs_run=len(vl),
                best_epoch=int(np.argmin(vl)) + 1, best_val_loss=float(min(vl)), failed=bool(min(vl) > 0.6))
    return m, mu.astype(np.float32), sd.astype(np.float32), info


def score_frames(m, mu, sd, base, frame_idx, xa_rows=None, k=None, F=None, bs_frames=4096, norm="train",
                 keep=None):
    """Score the given frames of a day. base: [rows, P*F]. xa_rows, if given, holds the target PMU's
    attacked rows of exactly these frames, in the same order ([len(frame_idx) * 50, F])."""
    out = np.empty(frame_idx.size, np.float32)
    contiguous = frame_idx.size > 1 and frame_idx[-1] - frame_idx[0] == frame_idx.size - 1
    for a0 in range(0, frame_idx.size, bs_frames):
        fi = frame_idx[a0:a0 + bs_frames]
        if contiguous:  # whole-day scoring: slice instead of fancy indexing
            chunk = base[fi[0] * ed.FPS:(fi[-1] + 1) * ed.FPS].copy()
        else:
            rows = (fi[:, None] * ed.FPS + np.arange(ed.FPS)[None, :]).ravel()
            chunk = base[rows].copy()
        if xa_rows is not None:
            chunk[:, k * F:(k + 1) * F] = xa_rows[a0 * ed.FPS:(a0 + fi.size) * ed.FPS]
        chunk -= mu
        chunk /= sd
        fr = ed.frames(chunk)
        if norm == "frame":
            fr = frame_std(fr)
        if keep is not None:
            fr = np.ascontiguousarray(fr[:, :, keep])
        out[a0:a0 + fi.size] = predict(m, fr, bs=128)
    return out


def keep_positive(xa, lab):
    """Frame labels, positive frame indices, and only the attacked PMU's rows of those frames."""
    y = ed.frame_labels(lab).astype(bool)
    pos = np.flatnonzero(y)
    rows = (pos[:, None] * ed.FPS + np.arange(ed.FPS)[None, :]).ravel()
    return y, pos, xa[rows].copy()


def frame_flags(X, present, date, transients):
    """Per-frame causes for E7: filled rows, feeder-wide transient (+-1 s), frequency spike."""
    filled = (~present.all(axis=1)).reshape(-1, ed.FPS).any(axis=1)
    fi = ed.FEATURES.index("freq") if "freq" in ed.FEATURES else 1
    exc = (np.abs(X[:, :, fi] - 50.0) > 0.2).any(axis=1).reshape(-1, ed.FPS).any(axis=1)
    tr = np.zeros(FR_DAY, bool)
    t0 = ed.day_start_ms(date)
    for _, e in transients[transients["date"] == date].iterrows():
        s = int((pd.Timestamp(e["start_utc"]).value // 10**6 - t0) // 1000)
        tr[max(0, s - 1): min(FR_DAY, s + int(e["duration_ms"]) // 1000 + 2)] = True
    return dict(filled=filled, transient=tr, spike=exc & ~tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C7")
    ap.add_argument("--target", type=int, default=None, help="compromised PMU; default: the config's own")
    ap.add_argument("--const-cols", default="", help="hold channels at their daily median, e.g. '1:vb_mag,vc_mag'")
    ap.add_argument("--drop-cols", default="", help="leave channels out of the input, e.g. '1:vb_mag,vc_mag'")
    ap.add_argument("--norm", choices=["train", "frame"], default="train",
                    help="frame: standardize each channel within each frame (E11 across days)")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--train-days", default=None, help="comma list; default: E6 per-config list of day_lists.json")
    ap.add_argument("--test-days", default=None, help="comma list; default: all clean days of the configuration")
    ap.add_argument("--replay-days", default=None, help="comma list; default: E8 days (C7 only)")
    ap.add_argument("--train-span", type=int, default=1,
                    help="train on the seed's six random hours of this many consecutive clean days (E4)")
    ap.add_argument("--extra-test-days", default="", help="comma list added to the test days (E7: fault days)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E3E7E8"))
    ap.add_argument("--big", default=os.environ.get("EPFL_E3E7E8", "/mnt/16TB/EPFL-PMU/experiments/E3E7E8"))
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    cfg = dl["configs"][a.config]
    pids = cfg["pmus"]
    target = a.target if a.target is not None else cfg["target"]
    k = pids.index(target)
    train_days = a.train_days.split(",") if a.train_days else dl["experiments"]["E6"]["per_config"][a.config]
    test_days = a.test_days.split(",") if a.test_days else cfg["clean_days"]
    test_days = test_days + [d for d in a.extra_test_days.split(",") if d and d not in test_days]
    replay_days = (a.replay_days.split(",") if a.replay_days else
                   (dl["experiments"]["E8"]["days"] if a.config == "C7" else []))
    kinds = a.attacks.split(",")
    keep = col_mask(pids, ed.FEATURES, a.drop_cols) if a.drop_cols else None
    os.makedirs(a.res, exist_ok=True)
    for d in ("models", "scores"):
        os.makedirs(os.path.join(a.big, d), exist_ok=True)
    transients = pd.read_csv(os.path.join(ROOT, "data_inventory", "network_transients.csv"))

    import keras
    import torch
    GcEveryEpoch = _gc_callback()
    log = open(os.path.join(a.big, "log.txt"), "a", buffering=1)

    def say(*m):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m)
        print(line, flush=True)
        log.write(line + "\n")

    json.dump(dict(config=a.config, pmus=pids, target=target, const_cols=a.const_cols,
                   drop_cols=a.drop_cols, norm=a.norm,
                   seeds=seeds, attacks=kinds, noa=a.noa,
                   train_days=train_days, test_days=test_days, replay_days=replay_days, protocol="E1b random 6 h",
                   started=datetime.datetime.now().isoformat()),
              open(os.path.join(a.res, f"meta_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)

    # ---------------- phase A: train ----------------
    # Only the weights are kept (as numpy arrays); one model per attack type lives on the GPU at
    # test time. Keeping all trained models on the GPU ran out of memory with 48 models.
    models = {}
    meta_m = {}  # key -> (days used for training, reference day for the gap)
    tinfo = []
    clean_sorted = sorted(cfg["clean_days"])
    P = len(pids)
    F = len(ed.FEATURES)
    prev_info = {}
    loaders = {}
    tcsv = os.path.join(a.res, "training.csv")
    if os.path.exists(tcsv):  # a previous attempt trained (some of) these models: reuse them
        for r in pd.read_csv(tcsv).to_dict("records"):
            prev_info[f"{r['train_day']}_{r['attack']}_s{r['seed']}"] = r
    for day in train_days:
        if a.train_span == 1:
            span_days = [day]
        else:
            i0 = clean_sorted.index(day)
            span_days = clean_sorted[i0:i0 + a.train_span]
        label = day if a.train_span == 1 else f"{day}+{len(span_days)}d"
        tags = {(kind, seed): f"{label}_{kind}_s{seed}" for kind in kinds for seed in seeds}
        have = {ks: os.path.exists(os.path.join(a.big, "models", t + ".weights.h5"))
                and os.path.exists(os.path.join(a.big, "models", t + "_norm.npz")) for ks, t in tags.items()}
        if all(have.values()):
            for (kind, seed), tag in tags.items():
                # one loader model per attack type: building a new model per saved file leaked GPU
                # memory (about 70 MB per model; 48 models exhausted the GPU before testing began)
                if kind not in loaders:
                    loaders[kind] = build_model(kind, (ed.FPS, P * F, 1), 1)
                m = loaders[kind]
                m.load_weights(os.path.join(a.big, "models", tag + ".weights.h5"))
                nz = np.load(os.path.join(a.big, "models", tag + "_norm.npz"))
                models[(label, kind, seed)] = (m.get_weights(), nz["mu"].astype(np.float32), nz["sd"].astype(np.float32))
                meta_m[(label, kind, seed)] = (set(span_days), span_days[-1])
                tinfo.append(prev_info.get(tag, dict(train_day=label, span_days=" ".join(span_days), attack=kind,
                                                     seed=seed, reused=True)))
                del m
            gc.collect(); torch.cuda.empty_cache()
            say(f"reused the saved models of {label}")
            continue
        if a.train_span == 1:
            span_days = [day]
            X, _, _ = ed.load_day(day, pids)
            F = X.shape[2]
            if a.const_cols:
                hold_const(X, pids, ed.FEATURES, a.const_cols)
            rows_by_seed = None
        else:  # several consecutive clean days: the seed's six hours from each
            i0 = clean_sorted.index(day)
            span_days = clean_sorted[i0:i0 + a.train_span]
            rows_by_seed = {s_: [] for s_ in seeds}
            for d_ in span_days:
                Xd, _, _ = ed.load_day(d_, pids)
                F = Xd.shape[2]
                if a.const_cols:
                    hold_const(Xd, pids, ed.FEATURES, a.const_cols)
                for s_ in seeds:
                    rows_by_seed[s_].append(train_rows(Xd, s_)[0])
                del Xd
                gc.collect()
            rows_by_seed = {s_: np.concatenate(v) for s_, v in rows_by_seed.items()}
        label = day if a.train_span == 1 else f"{day}+{len(span_days)}d"
        for kind in kinds:
            for seed in seeds:
                t1 = time.time()
                if rows_by_seed is None:
                    tr, hours = train_rows(X, seed)
                else:
                    tr, hours = rows_by_seed[seed].copy(), attacks.seed_for(seed, "hours").permutation(24)[:6]
                m, mu, sd, info = train_one(tr, P, F, hours, k, kind, a.noa, seed, day, a.max_epochs, keras, torch,
                                            GcEveryEpoch, norm=a.norm, keep=keep)
                del tr
                tag = f"{label}_{kind}_s{seed}"
                m.save_weights(os.path.join(a.big, "models", tag + ".weights.h5"))
                np.savez(os.path.join(a.big, "models", tag + "_norm.npz"), mu=mu, sd=sd)
                models[(label, kind, seed)] = (m.get_weights(), mu, sd)
                del m
                keras.backend.clear_session(); gc.collect(); torch.cuda.empty_cache()
                meta_m[(label, kind, seed)] = (set(span_days), span_days[-1])
                tinfo.append(dict(train_day=label, span_days=" ".join(span_days), attack=kind, seed=seed,
                                  train_s=round(time.time() - t1, 1), **info))
                say(f"trained {tag}: {info['epochs_run']} epochs, best val_loss {info['best_val_loss']:.4f}"
                    f"{' FAILED' if info['failed'] else ''}, {time.time() - t1:.0f}s")
        if rows_by_seed is None:
            del X
        del rows_by_seed
        gc.collect()
    pd.DataFrame(tinfo).to_csv(os.path.join(a.res, "training.csv"), index=False)

    # ---------------- phase B: test ----------------
    del loaders
    keras.backend.clear_session(); gc.collect(); torch.cuda.empty_cache()
    nch = int(keep.sum()) if keep is not None else P * F
    templates = {kind: build_model(kind, (ed.FPS, nch, 1), 1) for kind in kinds}
    torch.cuda.empty_cache()
    out_csv = os.path.join(a.res, "crossday_runs.csv")
    first = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
    done_days = set(pd.read_csv(out_csv)["test_day"]) if not first else set()  # resume after an interruption
    for t in test_days:
        if t in done_days:
            continue
        t0 = time.time()
        X, present, _ = ed.load_day(t, pids)
        F = X.shape[2]
        if a.const_cols:
            hold_const(X, pids, ed.FEATURES, a.const_cols)
        base = X.reshape(ed.ROWS_PER_DAY, P * F)
        flags = frame_flags(X, present, t, transients)
        all_frames = np.arange(FR_DAY)
        donor = None
        if t in replay_days:
            prev = (pd.Timestamp(t) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            Xp, _, _ = ed.load_day(prev, pids)
            donor = Xp[:, k, :].copy()
            del Xp
        rows = []
        # attacked versions of the day, one per (attack, seed), shared by all training days
        att = {}
        for kind in kinds:
            for seed in seeds:
                fn = attacks.mirror if kind == "ma" else attacks.rlv
                xa, lab, _ = fn(X[:, k, :], a.noa, attacks.seed_for(seed, kind, a.noa, "attack", "test", t))
                att[(kind, seed)] = keep_positive(xa, lab)
                del xa
                if donor is not None:
                    xr, labr, _ = attacks.replay(X[:, k, :], a.noa, attacks.seed_for(seed, "replay", a.noa, t), donor=donor)
                    att[("replay", seed)] = keep_positive(xr, labr)
                    del xr
        for (day, kind, seed), (wts, mu, sd) in models.items():
            used, ref = meta_m[(day, kind, seed)]
            if t in used:
                continue
            m = templates[kind]
            m.set_weights(wts)
            gap = (pd.Timestamp(t) - pd.Timestamp(ref)).days
            s_auth = score_frames(m, mu, sd, base, all_frames, norm=a.norm, keep=keep)
            np.save(os.path.join(a.big, "scores", f"{day}_{kind}_s{seed}__{t}_auth.npy"), s_auth.astype(np.float16))
            alarm = s_auth >= 0.5
            e7 = dict(alarms=int(alarm.sum()), alarms_filled=int((alarm & flags["filled"]).sum()),
                      alarms_transient=int((alarm & flags["transient"]).sum()),
                      alarms_spike=int((alarm & flags["spike"]).sum()),
                      alarms_none=int((alarm & ~flags["filled"] & ~flags["transient"] & ~flags["spike"]).sum()))
            tests = [(kind, "same attack")] + ([("replay", "replay")] if donor is not None else [])
            for akey, ttype in tests:
                y, pos, xa_rows = att[(akey, seed)]
                s_pos = score_frames(m, mu, sd, base, pos, xa_rows, k, F, norm=a.norm, keep=keep)
                sc = s_auth.copy()
                sc[pos] = s_pos
                met = metrics(y, sc)
                rows.append(dict(train_day=day, test_day=t, gap_days=gap, model_attack=kind, test_attack=akey,
                                 test_type=ttype, seed=seed, noa=a.noa, prevalence=float(y.mean()), **met, **e7))
        if not rows:  # every model of this run was trained on this day
            say(f"skipped {t}: it is a training day of every model")
            del X, base, att, donor
            gc.collect()
            continue
        new = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
        with open(out_csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        first = False
        same = pd.DataFrame(rows)
        same = same[same.test_type == "same attack"]
        say(f"tested {t}: {len(rows)} rows in {time.time() - t0:.0f}s; mean TPR "
            + ", ".join(f"{g}: {v:.3f}" for g, v in same.groupby("model_attack").TPR.mean().items())
            + "; alarms/day " + ", ".join(f"{g}: {v:.0f}" for g, v in same.groupby("model_attack").alarms.mean().items()))
        del X, base, att, donor
        gc.collect()
    say("cross-day run finished")


if __name__ == "__main__":
    main()
