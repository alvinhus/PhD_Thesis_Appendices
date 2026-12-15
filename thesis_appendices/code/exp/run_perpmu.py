"""E6: per-PMU CNN and transfer between network configurations.

The joint-frame CNNs see all PMUs of one configuration (50 x 9P), so they cannot be applied to
another configuration. The per-PMU model sees one PMU at a time:
  * input: the 50 x 9 frame of one PMU, standardized within the frame (each channel minus its frame
    mean, divided by its frame standard deviation, 0 where that is 0), so that PMUs that report on
    different scales (PMU 6: 1.05 pu in 2014, 0.026 pu in 2019) look alike;
  * training: six seeded random hours of the source day; every PMU is attacked independently (own
    placement), so the model cannot learn which PMU is attacked; RLV-CNN architecture for both
    attacks (MA-CNN's second pooling does not fit a 9-column frame);
  * detection: a one-second frame of the network is flagged when any PMU's score is >= 0.5, and the
    PMU with the highest score is the suspect (localization);
  * test: on each target configuration, the configuration's compromised PMU is attacked at the test
    density; the other PMUs stay authentic.
Transfer: models trained on C7 (15 Mar 2019) and B5 (5 Aug 2014) are tested on eight clean days of
each configuration, first as trained and then after fine-tuning for five epochs on six random hours
of the first of those days (which is then excluded from the test).

Run: KERAS_BACKEND=torch ~/.venvs/epfl-pmu/bin/python run_perpmu.py --seeds 0-2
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402
from run_e1 import build_model, metrics, predict, _gc_callback  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FPS = ed.FPS


def frame_norm(fr):
    """fr: [n, 50, 9] -> standardized within each frame and channel (float32)."""
    m = fr.mean(axis=1, keepdims=True)
    s = fr.std(axis=1, keepdims=True)
    out = (fr - m) / np.where(s > 0, s, 1.0)
    return out.astype(np.float32)


def train_set(X, seed, kind, noa, tag):
    """Six random hours of a day; every PMU attacked independently. Returns frames [n, 50, 9, 1], labels."""
    hours = attacks.seed_for(seed, "hours").permutation(24)[:6]
    fn = attacks.mirror if kind == "ma" else attacks.rlv
    xs, ys = [], []
    for p in range(X.shape[1]):
        x = np.concatenate([X[h * H:(h + 1) * H, p, :] for h in hours])
        xa, lab, _ = fn(x, noa, attacks.seed_for(seed, kind, noa, "perpmu", tag, p))
        xs.append(frame_norm(xa.reshape(-1, FPS, xa.shape[1])))
        ys.append(ed.frame_labels(lab))
        del x, xa
    return np.concatenate(xs)[..., None], np.concatenate(ys).astype(np.float32), hours


def fit(m, xs, ys, seed, kind, noa, tag, epochs, keras, GcEveryEpoch):
    ids = attacks.seed_for(seed, kind, noa, "val", tag).permutation(ys.size)
    is_val = np.zeros(ys.size, bool)
    is_val[ids[: int(round(ys.size * 0.2))]] = True
    n1 = float(ys[~is_val].sum())
    n = float((~is_val).sum())
    cw = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}
    cb = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
          keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True), GcEveryEpoch()]
    h = m.fit(xs[~is_val], ys[~is_val], validation_data=(xs[is_val], ys[is_val]), class_weight=cw, batch_size=512,
              epochs=epochs, callbacks=cb, verbose=0)
    vl = list(h.history["val_loss"])
    return dict(epochs_run=len(vl), best_epoch=int(np.argmin(vl)) + 1, best_val_loss=float(min(vl)))


def score_day(m, X, k, xa_target):
    """Scores [frames, P] for one day; the target PMU's rows replaced by xa_target (or None)."""
    nf = X.shape[0] // FPS
    P = X.shape[1]
    out = np.empty((nf, P), np.float32)
    for p in range(P):
        x = xa_target if (p == k and xa_target is not None) else X[:, p, :]
        for c0 in range(0, nf, 8192):
            c1 = min(nf, c0 + 8192)
            fr = frame_norm(x[c0 * FPS:c1 * FPS].reshape(-1, FPS, x.shape[1]))
            out[c0:c1, p] = predict(m, fr[..., None])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--sources", default="C7:2019-03-15,B5:2014-08-05")
    ap.add_argument("--targets", default="B5,B4,C5,C7")
    ap.add_argument("--days-per-config", type=int, default=8)
    ap.add_argument("--ft-epochs", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E6"))
    ap.add_argument("--big", default=os.environ.get("EPFL_E6_BIG", "/mnt/16TB/EPFL-PMU/experiments/E6"))
    ap.add_argument("--reuse", action="store_true",
                    help="load the saved source models from --big instead of training them again")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    kinds = a.attacks.split(",")
    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    os.makedirs(a.res, exist_ok=True)
    os.makedirs(os.path.join(a.big, "models"), exist_ok=True)
    import keras
    import torch
    GcEveryEpoch = _gc_callback()
    log = open(os.path.join(a.big, "log.txt"), "a", buffering=1)

    def say(*msg):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in msg)
        print(line, flush=True)
        log.write(line + "\n")

    # ---------------- train the source models ----------------
    base_models = {}
    for src in a.sources.split(","):
        cfg_name, day = src.split(":")
        pids = dl["configs"][cfg_name]["pmus"]
        X, _, _ = ed.load_day(day, pids)
        for kind in kinds:
            for seed in seeds:
                t1 = time.time()
                xs, ys, hours = train_set(X, seed, kind, a.noa, day)
                keras.utils.set_random_seed(int(attacks.seed_for(seed, kind, a.noa, "init", "perpmu", day).integers(2**31)))
                m = build_model("rlv", xs.shape[1:], 1)
                tag = f"{cfg_name}_{day}_{kind}_s{seed}"
                wpath = os.path.join(a.big, "models", tag + ".weights.h5")
                if a.reuse and os.path.exists(wpath):
                    # Rerun of the B5 target after the loader fix reuses the same networks
                    m.load_weights(wpath)
                    del xs, ys
                    base_models[(cfg_name, kind, seed)] = m
                    say(f"reused {tag}")
                    continue
                info = fit(m, xs, ys, seed, kind, a.noa, day, a.max_epochs or 50, keras, GcEveryEpoch)
                del xs, ys
                gc.collect(); torch.cuda.empty_cache()
                m.save_weights(wpath)
                base_models[(cfg_name, kind, seed)] = m
                say(f"trained {tag}: {info['epochs_run']} epochs, val_loss {info['best_val_loss']:.4f}, {time.time() - t1:.0f}s")
        del X
        gc.collect()

    # ---------------- test on every target configuration ----------------
    out_csv = os.path.join(a.res, "perpmu_runs.csv")
    for tgt in a.targets.split(","):
        cfg = dl["configs"][tgt]
        pids, target = cfg["pmus"], cfg["target"]
        k = pids.index(target)
        days = dl["experiments"]["E6"]["per_config"][tgt][: a.days_per_config]
        ft_day, test_days = days[0], days[1:]
        # fine-tuned copies of every source model on the first day of the target configuration
        Xft, _, _ = ed.load_day(ft_day, pids)
        tuned = {}
        for (src, kind, seed), m in base_models.items():
            if src == tgt:
                continue
            xs, ys, _ = train_set(Xft, seed, kind, a.noa, "ft" + ft_day)
            m2 = build_model("rlv", xs.shape[1:], 1)
            m2.set_weights(m.get_weights())
            info = fit(m2, xs, ys, seed, kind, a.noa, "ft" + ft_day, a.ft_epochs, keras, GcEveryEpoch)
            del xs, ys
            gc.collect(); torch.cuda.empty_cache()
            tuned[(src, kind, seed)] = m2
            say(f"fine-tuned {src}->{tgt} {kind} s{seed} on {ft_day}: val_loss {info['best_val_loss']:.4f}")
        del Xft
        for t in test_days:
            t0 = time.time()
            X, present, _ = ed.load_day(t, pids)
            rows = []
            for kind in kinds:
                for seed in seeds:
                    fn = attacks.mirror if kind == "ma" else attacks.rlv
                    xa, lab, _ = fn(X[:, k, :], a.noa, attacks.seed_for(seed, kind, a.noa, "perpmu-test", t))
                    y = ed.frame_labels(lab).astype(bool)
                    cands = [(src, "as trained", base_models[(src, kind, seed)]) for src in {s_ for s_, _, _ in base_models}]
                    cands += [(src, "fine-tuned", tuned[(src, kind, seed)]) for src in {s_ for s_, _, _ in tuned}]
                    for src, mode, m in cands:
                        sc = score_day(m, X, k, xa)
                        top = sc.max(axis=1)
                        met = metrics(y, top)
                        hit = (top >= 0.5) & y
                        loc = float((sc[hit].argmax(axis=1) == k).mean()) if hit.any() else float("nan")
                        auth = np.delete(sc, k, axis=1)
                        rows.append(dict(source=src, target=tgt, mode=mode, attack=kind, seed=seed, test_day=t,
                                         same_config=src == tgt, noa=a.noa, prevalence=float(y.mean()),
                                         localization=loc, other_pmu_alarm_rate=float((auth >= 0.5).mean()), **met))
                    del xa
            new = not os.path.exists(out_csv)
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)
            say(f"tested {tgt} {t}: {len(rows)} rows in {time.time() - t0:.0f}s")
            del X
            gc.collect()
    say("E6 finished")


if __name__ == "__main__":
    main()
