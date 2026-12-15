"""E3/E7 for the baselines: gradient-boosted trees (GBT) and the two rules across days of C7.

Added because the GBT result of E2 is within-day only. The design is that of run_crossday.py (E3/E7 of the CNNs):
  * one GBT per (training day, attack, seed), trained on the seed's six random hours of the
    training day, attacked at 15k rows per hour with exactly the CNN's training attack seed;
    two variants: all nine channels per PMU ("gbt", as in E2) and latency left out ("gbt_nolat");
  * each model is tested on every other clean day of C7, attacked with the CNN's test seed (E3),
    and on the authentic day (E7: alarms per day and their catalogued causes);
  * the rules (freeze k = 5, 10, 25; mirror) need no training; they are scored on the same
    attacked and authentic days.
GBT and its features are those of run_baselines.py (E2), with one implementation change for
speed: eight of the nine per-channel features are either scale-free or proportional to 1/sd, so
they are computed once per day from the unstandardized frames and rescaled per model; only the
deviation from the median of the PMUs is recomputed per model. Lag-one autocorrelation and the
time-reversal score are 0 for a constant channel (instead of a 1e-12 regularizer), which makes
them exactly scale-free. Training and testing use the same function.
Frames are classified independently, so negatives are taken from the authentic pass.

Run (CPU):  ~/.venvs/epfl-pmu/bin/python run_crossday_baselines.py --workers 2
"""
import argparse
import csv
import datetime
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attacks  # noqa: E402
import epfl_data as ed  # noqa: E402
from run_baselines import longest_run, metrics, rules  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H = attacks.HOUR_ROWS
FR_DAY = ed.ROWS_PER_DAY // ed.FPS
CHUNK = 4096


def raw_parts(fr):
    """fr: [n, 50, C] unstandardized -> dict of per-channel features [n, C] (before scaling)."""
    d = np.diff(fr, axis=1)
    ad = np.abs(d)
    x0 = fr - fr.mean(axis=1, keepdims=True)
    var = (x0 ** 2).mean(axis=1)
    ac1 = np.zeros_like(var)
    np.divide((x0[:, 1:] * x0[:, :-1]).mean(axis=1), var, out=ac1, where=var > 0)
    a, b = x0[:, :25], x0[:, 49:24:-1]
    den = np.sqrt((a ** 2).mean(axis=1) * (b ** 2).mean(axis=1))
    rev = np.zeros_like(den)
    np.divide((a * b).mean(axis=1), den, out=rev, where=den > 0)
    return dict(std=fr.std(axis=1), ptp=np.ptp(fr, axis=1), mad=ad.mean(axis=1), maxd=ad.max(axis=1),
                zeros=(d == 0).sum(axis=1).astype(np.float32), run=longest_run(d == 0).astype(np.float32),
                ac1=ac1, rev=rev)


def day_parts(fr_all, idx=None):
    """Raw parts for the frames idx (all frames if None) of fr_all [n, 50, C], in chunks."""
    n = fr_all.shape[0] if idx is None else idx.size
    out = None
    for c0 in range(0, n, CHUNK):
        sl = slice(c0, min(n, c0 + CHUNK))
        fr = fr_all[sl] if idx is None else fr_all[idx[sl]]
        p = raw_parts(fr)
        if out is None:
            out = {k: np.empty((n, v.shape[1]), np.float32) for k, v in p.items()}
        for k, v in p.items():
            out[k][sl] = v
    return out


def inter_feature(fr_all, mu, sd, P, F, idx=None):
    """SD over the frame of (standardized channel - median of that channel over the PMUs)."""
    from concurrent.futures import ThreadPoolExecutor
    n = fr_all.shape[0] if idx is None else idx.size
    out = np.empty((n, P * F), np.float32)
    mid = (P - 1) // 2

    def one(c0):  # numpy releases the GIL here, so chunks run in parallel threads
        sl = slice(c0, min(n, c0 + CHUNK))
        fr = fr_all[sl] if idx is None else fr_all[idx[sl]]
        g = ((fr - mu) / sd).reshape(-1, ed.FPS, P, F)
        if P % 2:
            med = np.partition(g, mid, axis=2)[:, :, mid:mid + 1, :]
        else:
            med = np.median(g, axis=2, keepdims=True)
        out[sl] = (g - med).std(axis=1).reshape(-1, P * F)

    with ThreadPoolExecutor(int(os.environ.get("OMP_NUM_THREADS", "3"))) as ex:
        list(ex.map(one, range(0, n, CHUNK)))
    return out


def assemble(parts, inter, sd):
    """Feature matrix in the order of run_baselines.frame_features (each block P*F wide)."""
    s = sd.astype(np.float32)
    return np.concatenate([parts["std"] / s, parts["ptp"] / s, parts["mad"] / s, parts["maxd"] / s,
                           parts["zeros"], parts["run"], parts["ac1"], parts["rev"], inter], axis=1)


def feat_cols(P, F, keep):
    """Column indices of the 9 feature blocks restricted to the channels in keep (per PMU)."""
    ch = np.array([p * F + f for p in range(P) for f in keep])
    return np.concatenate([b * P * F + ch for b in range(9)])


def train_rows(X, seed):
    hours = attacks.seed_for(seed, "hours").permutation(24)[:6]
    P, F = X.shape[1], X.shape[2]
    return np.concatenate([X[h * H:(h + 1) * H] for h in hours]).reshape(6 * H, P * F), hours


# ------------------------------------------------------------------ phase A (one worker per day)
def train_day(args):
    day, pids, k, kinds, seeds, noa, variants, model_dir = args
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, _, _ = ed.load_day(day, pids)
    P, F = X.shape[1], X.shape[2]
    out = []
    for kind in kinds:
        fn = attacks.mirror if kind == "ma" else attacks.rlv
        for seed in seeds:
            t0 = time.time()
            tr, hours = train_rows(X, seed)
            xa, lab, _ = fn(tr[:, k * F:(k + 1) * F].copy(), noa,
                            attacks.seed_for(seed, kind, noa, "attack", "train", day))
            tr[:, k * F:(k + 1) * F] = xa
            y = ed.frame_labels(lab)
            mu = tr.mean(axis=0, dtype=np.float64).astype(np.float32)  # as in E2: all six training hours
            sd = tr.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
            sd[sd == 0] = 1
            fr = ed.frames(tr)[..., 0]
            feats = assemble(day_parts(fr), inter_feature(fr, mu, sd, P, F), sd)
            for vname, keep in variants.items():
                cols = feat_cols(P, F, keep)
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                                     early_stopping=True, validation_fraction=0.2,
                                                     random_state=seed)
                clf.fit(feats[:, cols], y)
                tag = f"{day}_{kind}_s{seed}_{vname}"
                with open(os.path.join(model_dir, tag + ".pkl"), "wb") as fh:
                    pickle.dump(dict(clf=clf, mu=mu, sd=sd, cols=cols), fh)
                out.append(dict(train_day=day, attack=kind, seed=seed, method=vname,
                                train_hours=" ".join(map(str, sorted(hours.tolist()))),
                                n_iter=int(clf.n_iter_), train_s=round(time.time() - t0, 1)))
            del tr, xa, lab, fr, feats
    return out


# ------------------------------------------------------------------ phase B (one worker per test day)
def test_day(args):
    t, pids, k, kinds, seeds, noa, models, model_dir, flags_fn_args = args
    from run_crossday import frame_flags  # noqa: E402  (no keras import at module level there)
    import pandas as pd
    t0 = time.time()
    X, present, _ = ed.load_day(t, pids)
    P, F = X.shape[1], X.shape[2]
    base = X.reshape(ed.ROWS_PER_DAY, P * F)
    meas = [i for i, f in enumerate(ed.FEATURES) if f != "latency"]
    transients = pd.read_csv(flags_fn_args)
    flags = frame_flags(X, present, t, transients)
    fr_all = ed.frames(base)[..., 0]
    none = ~flags["filled"] & ~flags["transient"] & ~flags["spike"]

    def e7(alarm):
        return dict(alarms=int(alarm.sum()), alarms_filled=int((alarm & flags["filled"]).sum()),
                    alarms_transient=int((alarm & flags["transient"]).sum()),
                    alarms_spike=int((alarm & flags["spike"]).sum()), alarms_none=int((alarm & none).sum()))

    rows = []
    # rules on the authentic day (training-free: the same for every model)
    r_auth = {m: np.empty(FR_DAY, np.float32) for m in ("freeze_5", "freeze_10", "freeze_25", "mirror")}
    for c0 in range(0, FR_DAY, 8192):
        r = rules(fr_all[c0:c0 + 8192], P, F, meas)
        for m in r_auth:
            r_auth[m][c0:c0 + 8192] = r[m]
    parts_auth = day_parts(fr_all)
    # attacked versions (only the positive frames are needed: frames are classified independently)
    att = {}
    for kind in kinds:
        fn = attacks.mirror if kind == "ma" else attacks.rlv
        for seed in seeds:
            xa, lab, _ = fn(X[:, k, :], noa, attacks.seed_for(seed, kind, noa, "attack", "test", t))
            y = ed.frame_labels(lab).astype(bool)
            pos = np.flatnonzero(y)
            rws = (pos[:, None] * ed.FPS + np.arange(ed.FPS)[None, :]).ravel()
            frp = base[rws].copy()
            frp[:, k * F:(k + 1) * F] = xa[rws]
            frp = frp.reshape(pos.size, ed.FPS, P * F)
            rr = {m: np.empty(pos.size, np.float32) for m in r_auth}
            for c0 in range(0, pos.size, 8192):
                r = rules(frp[c0:c0 + 8192], P, F, meas)
                for m in rr:
                    rr[m][c0:c0 + 8192] = r[m]
            for m in r_auth:
                sc = r_auth[m].copy()
                sc[pos] = rr[m]
                rows.append(dict(train_day="", test_day=t, gap_days="", method=m, model_attack=kind, seed=seed,
                                 noa=noa, prevalence=float(y.mean()), **metrics(y, sc), **e7(r_auth[m] >= 0.5)))
            att[(kind, seed)] = (y, pos, frp, day_parts(frp))
            del xa, lab
    # GBT models; the variants of one (day, attack, seed) share their standardization, so the
    # feature matrices are built once per group and each variant takes its columns
    groups = {}
    for (day, kind, seed, vname) in models:
        if day != t:
            groups.setdefault((day, kind, seed), []).append(vname)
    for (day, kind, seed), vnames in groups.items():
        mds = {}
        for vname in vnames:
            with open(os.path.join(model_dir, f"{day}_{kind}_s{seed}_{vname}.pkl"), "rb") as fh:
                mds[vname] = pickle.load(fh)
        md0 = mds[vnames[0]]
        mu, sd = md0["mu"], md0["sd"]
        X_auth = assemble(parts_auth, inter_feature(fr_all, mu, sd, P, F), sd)
        y, pos, frp, parts_pos = att[(kind, seed)]
        X_pos = assemble(parts_pos, inter_feature(frp, mu, sd, P, F), sd)
        gap = (pd.Timestamp(t) - pd.Timestamp(day)).days
        for vname, md in mds.items():
            assert np.array_equal(md["mu"], mu) and np.array_equal(md["sd"], sd)
            clf, cols = md["clf"], md["cols"]
            s_auth = clf.predict_proba(X_auth[:, cols])[:, 1]
            s_pos = clf.predict_proba(X_pos[:, cols])[:, 1]
            sc = s_auth.copy()
            sc[pos] = s_pos
            rows.append(dict(train_day=day, test_day=t, gap_days=gap, method=vname, model_attack=kind, seed=seed,
                             noa=noa, prevalence=float(y.mean()), **metrics(y, sc), **e7(s_auth >= 0.5)))
        del X_auth, X_pos
    return t, rows, round(time.time() - t0)


def pool_size(wanted, gb_per_worker=3.5):
    """Fewer workers when the machine is short of memory (each worker holds about 3 GB)."""
    try:
        avail = [int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0] / 2**20
    except (OSError, IndexError, ValueError):
        return wanted
    return max(1, min(wanted, int(avail // gb_per_worker)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C7")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--attacks", default="rlv,ma")
    ap.add_argument("--noa", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3, help="OpenMP threads per worker")
    ap.add_argument("--test-days", default=None)
    ap.add_argument("--res", default=os.path.join(ROOT, "results", "E3E7_baselines"))
    ap.add_argument("--big", default=os.environ.get("EPFL_E3E7_BASELINES_BIG", "/mnt/16TB/EPFL-PMU/experiments/E3E7_baselines"))
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    dl = json.load(open(os.path.join(ROOT, "experiments", "day_lists.json")))
    cfg = dl["configs"][a.config]
    pids, target = cfg["pmus"], cfg["target"]
    k = pids.index(target)
    train_days = dl["experiments"]["E6"]["per_config"][a.config]  # the E3 training days
    test_days = a.test_days.split(",") if a.test_days else cfg["clean_days"]
    kinds = a.attacks.split(",")
    F = len(ed.FEATURES)
    variants = {"gbt": list(range(F)), "gbt_nolat": [i for i, f in enumerate(ed.FEATURES) if f != "latency"]}
    model_dir = os.path.join(a.big, "models")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(a.res, exist_ok=True)
    log = open(os.path.join(a.big, "log.txt"), "a", buffering=1)

    def say(*m):
        line = f"{datetime.datetime.now():%F %T} " + " ".join(str(x) for x in m)
        print(line, flush=True)
        log.write(line + "\n")

    json.dump(dict(config=a.config, pmus=pids, target=target, seeds=seeds, attacks=kinds, noa=a.noa,
                   train_days=train_days, test_days=test_days, variants=variants,
                   started=datetime.datetime.now().isoformat()),
              open(os.path.join(a.res, f"meta_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)
    ctx = mp.get_context("spawn")  # no OpenMP state is shared with the workers
    tcsv = os.path.join(a.res, "training.csv")
    models = [(d, kd, s, v) for d in train_days for kd in kinds for s in seeds for v in variants]
    missing = [d for d in train_days if not all(
        os.path.exists(os.path.join(model_dir, f"{d}_{kd}_s{s}_{v}.pkl")) for kd in kinds for s in seeds for v in variants)]
    if missing:
        nw = pool_size(a.workers)
        say(f"phase A: {len(missing)} training days, {nw} worker(s)")
        with ctx.Pool(nw) as pool:
            for info in pool.imap_unordered(train_day, [(d, pids, k, kinds, seeds, a.noa, variants, model_dir)
                                                        for d in missing]):
                new = not os.path.exists(tcsv)
                with open(tcsv, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(info[0]))
                    if new:
                        w.writeheader()
                    w.writerows(info)
                say(f"trained {info[0]['train_day']}: " + ", ".join(
                    f"{r['attack']} s{r['seed']} {r['method']} {r['n_iter']} it" for r in info))
    out_csv = os.path.join(a.res, "crossday_baselines.csv")
    done = set()
    if os.path.exists(out_csv):
        import pandas as pd
        done = set(pd.read_csv(out_csv)["test_day"])
    todo = [t for t in test_days if t not in done]
    tfile = os.path.join(ROOT, "data_inventory", "network_transients.csv")
    nw = pool_size(a.workers)
    say(f"phase B: {len(todo)} test days, {nw} worker(s)")
    with ctx.Pool(nw) as pool:
        for t, rows, sec in pool.imap_unordered(test_day, [(t, pids, k, kinds, seeds, a.noa, models, model_dir, tfile)
                                                           for t in todo]):
            new = not os.path.exists(out_csv)
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)
            g = {}
            for r in rows:
                if r["train_day"]:
                    g.setdefault((r["method"], r["model_attack"]), []).append(r["MCC"])
            say(f"tested {t} in {sec}s: " + "; ".join(f"{m} {kd} MCC {np.mean(v):.3f}" for (m, kd), v in sorted(g.items())))
    say("cross-day baselines finished")


if __name__ == "__main__":
    main()
