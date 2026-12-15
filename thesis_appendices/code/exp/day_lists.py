#!/usr/bin/env python3
"""Build the fixed day lists for experiments E1-E8 from the data inventory (no randomness).

Inputs (written by code/pipeline): data_inventory/day_summary.csv, day_unit_coverage.csv,
network_transients.csv, and the frequency-events file at $EPFL_FREQ_EVENTS (see below).

Clean day = every PMU of the configuration is >= 99 % complete and no PMU has a frequency
measurement fault that day. Days with network transients stay clean for training and testing
(they are real grid behaviour) but are listed, and E7 also reports the fault days separately.

Writes experiments/day_lists.json and experiments/DAY_LISTS.md.
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
INV = os.path.join(ROOT, "data_inventory")
OUTD = os.path.join(ROOT, "experiments")
FREQ = os.environ.get("EPFL_FREQ_EVENTS", "/mnt/16TB/EPFL-PMU/meta/pass2/freq_events.parquet")

CONFIGS = {  # name: (PMU set, first, last, default compromised PMU)
    "B5": ("2,3,4,5,6", "2014-08-04", "2015-08-31", 2),   # file layouts A then B, same five PMUs
    "B4": ("2,3,4,5", "2015-10-01", "2016-06-30", 2),
    "C5": ("2,3,4,5,6", "2018-07-01", "2018-12-31", 2),
    "C7": ("1,2,3,4,5,6,10", "2019-03-01", "2019-04-30", 1),
}


def spaced(days, n):
    """n days spread evenly over a sorted list (first and last included)."""
    days = sorted(days)
    if len(days) <= n:
        return days
    idx = sorted({round(i * (len(days) - 1) / (n - 1)) for i in range(n)})
    return [days[i] for i in idx]


def main():
    ds = pd.read_csv(os.path.join(INV, "day_summary.csv"), dtype={"pmus": str})
    fault_days = set()
    fault_detail = {}
    if os.path.exists(FREQ):
        fe = pd.read_parquet(FREQ)
        f = fe[fe["category"].str.contains("fault")]
        for d, g in f.groupby("date"):
            fault_days.add(d)
            fault_detail[d] = ",".join(sorted(g["unit"].unique()))
    tr_path = os.path.join(INV, "network_transients.csv")
    transient_days = set(pd.read_csv(tr_path)["date"]) if os.path.exists(tr_path) else set()

    out = dict(generated=pd.Timestamp.now().isoformat(timespec="seconds"),
               rule="clean = all PMUs of the configuration >= 99 % complete and no frequency measurement fault",
               configs={})
    for name, (pm, first, last, target) in CONFIGS.items():
        c = ds[(ds["pmus"] == pm) & (ds["date"] >= first) & (ds["date"] <= last)]
        full = c[c["compl_min"] >= 0.99]["date"].tolist()
        clean = [d for d in full if d not in fault_days]
        out["configs"][name] = dict(pmus=[int(x) for x in pm.split(",")], target=target, first=first, last=last,
                                    days_with_data=len(c), full_days=len(full), clean_days=clean,
                                    fault_days={d: fault_detail[d] for d in sorted(set(c["date"]) & fault_days)},
                                    transient_days=sorted(set(clean) & transient_days))
    C7 = out["configs"]["C7"]["clean_days"]
    B5 = out["configs"]["B5"]["clean_days"]
    near = sorted([d for d in C7 if d != "2019-03-15"], key=lambda d: abs(pd.Timestamp(d) - pd.Timestamp("2019-03-15")))
    e2 = ["2019-03-15"] + sorted(near[:2])
    prev_ok = [d for d in C7 if (pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d") in C7]
    b5_drift = [d for d in B5 if d <= "2015-05-31"]
    e4_sparse = b5_drift[::8]
    e4_dense = [d for d in B5 if "2014-11-01" <= d <= "2014-12-31"]
    out["experiments"] = {
        "E1": dict(config="C7", days=["2019-03-15"], note="thesis day; 6 h train / 18 h test",
                   is_clean="2019-03-15" in C7),
        "E2": dict(config="C7", days=e2, note="density grid; thesis day plus the two nearest clean days"),
        "E3": dict(config="C7", days=C7, note="train on one day, test on the others"),
        "E4": dict(config="B5", sparse=e4_sparse, dense=e4_dense,
                   note="drift: every 8th clean day Aug 2014-May 2015, plus all clean Nov-Dec 2014 days"),
        "E5": dict(config="C7", days=e2, note="PMU sweep: each PMU compromised in turn"),
        "E6": dict(per_config={k: spaced(v["clean_days"], 8) for k, v in out["configs"].items()},
                   note="cross-configuration: per-PMU models, up to 8 evenly spaced clean days each"),
        "E7": dict(clean={k: spaced(v["clean_days"], 12) for k, v in out["configs"].items()},
                   natural_anomaly_days={k: sorted(v["fault_days"]) for k, v in out["configs"].items()},
                   transient_days={k: v["transient_days"] for k, v in out["configs"].items()},
                   note="no injected attacks: alarms per day on clean days and on natural-anomaly days"),
        "E8": dict(config="C7", days=spaced(prev_ok, 3), donor="previous day, same PMU",
                   note="unseen replay attack; each test day's previous day is clean too"),
    }
    os.makedirs(OUTD, exist_ok=True)
    with open(os.path.join(OUTD, "day_lists.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    L = ["# Experiment day lists\n", f"Generated {out['generated']} by `code/exp/day_lists.py` from the data inventory. "
         f"Rule: {out['rule']}. Days with network transients stay in (real grid behaviour).\n",
         "## Configurations\n", "| config | PMUs | compromised | period | days with data | full | clean | fault days |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in out["configs"].items():
        L.append(f"| {k} | {','.join(map(str, v['pmus']))} | PMU{v['target']} | {v['first']} to {v['last']} | "
                 f"{v['days_with_data']} | {v['full_days']} | {len(v['clean_days'])} | "
                 f"{', '.join(f'{d} ({u})' for d, u in v['fault_days'].items()) or '-'} |")
    L.append("\n## Per experiment\n")
    for e, v in out["experiments"].items():
        L.append(f"**{e}** ({v.get('config', 'all')}): {v['note']}")
        for key in ("days", "sparse", "dense"):
            if key in v:
                L.append(f"- {key} ({len(v[key])}): {', '.join(v[key])}")
        for key in ("per_config", "clean", "natural_anomaly_days", "transient_days"):
            if key in v:
                for c, ds_ in v[key].items():
                    L.append(f"- {key} {c} ({len(ds_)}): {', '.join(ds_) or '-'}")
        L.append("")
    with open(os.path.join(OUTD, "DAY_LISTS.md"), "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
