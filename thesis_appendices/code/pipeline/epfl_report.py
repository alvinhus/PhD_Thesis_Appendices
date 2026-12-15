#!/usr/bin/env python3
"""
Build the data-inventory report from pass-1 metadata.

Reads  <meta>/archives/*.json, <meta>/members/*.parquet, <meta>/chanstats/*.parquet
Writes <report>/DATA_REPORT.md, CSV tables and PNG figures.

Safe to run repeatedly while pass 1 is still running (interim report).
Dates of layout-A (2014) files are the local-time dates in the file names;
layouts B and C use UTC dates.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FPS = 50
ROWS_PER_DAY = 24 * 3600 * FPS


def load(meta):
    arch = []
    for f in glob.glob(os.path.join(meta, "archives", "*.json")):
        with open(f) as fh:
            arch.append(json.load(fh))
    arch = pd.DataFrame(arch)
    mem = [pq.read_table(f).to_pandas() for f in glob.glob(os.path.join(meta, "members", "*.parquet"))]
    mem = pd.concat(mem, ignore_index=True, sort=False) if mem else pd.DataFrame()
    ch = [pq.read_table(f).to_pandas() for f in glob.glob(os.path.join(meta, "chanstats", "*.parquet"))]
    ch = pd.concat(ch, ignore_index=True, sort=False) if ch else pd.DataFrame()
    return arch, mem, ch


def col(df, name, default=np.nan):
    return df[name] if name in df else pd.Series(default, index=df.index)


def md_table(df, floatfmt="{:.3g}"):
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    out = "| " + " | ".join(str(c) for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out += "| " + " | ".join(cells) + " |\n"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.report, "figures"), exist_ok=True)
    arch, mem, ch = load(a.meta)
    if mem.empty:
        print("no members yet")
        return

    data = mem[mem["type"].isin(["pmu", "se"])].copy()
    data["pid"] = data["pid"].astype(int)
    data["hour"] = data["hour"].astype(int)
    data["unit"] = np.where(data["type"] == "se", "SE", "PMU" + data["pid"].astype(str))
    data["n_rows"] = col(data, "n_rows", 0).fillna(0)

    # ---------------- per day x unit ----------------
    g = data.groupby(["date", "unit", "type", "pid", "layout"], dropna=False)
    du = g.agg(hours=("hour", "nunique"), rows=("n_rows", "sum"),
               missing_frames=("missing_frames", "sum") if "missing_frames" in data else ("n_rows", "size"),
               gaps=("n_gaps", "sum") if "n_gaps" in data else ("n_rows", "size"),
               dup_ts=("n_dup_ts", "sum") if "n_dup_ts" in data else ("n_rows", "size"),
               backwards=("n_backwards", "sum") if "n_backwards" in data else ("n_rows", "size"),
               frz50=("row_frz_runs50", "sum"), frz_max=("row_frz_max", "max"),
               ).reset_index()
    for extra, how in [("gps_unlocked", "sum"), ("lat_p50", "median"), ("lat_p99", "max"), ("lat_neg", "sum"),
                       ("f_absdev_max", "max"), ("va_pu_mean", "mean"), ("n_invalid", "sum")]:
        if extra in data:
            du[extra] = g[extra].agg(how).values
    du["completeness"] = du["rows"] / ROWS_PER_DAY
    du.to_csv(os.path.join(a.report, "day_unit_coverage.csv"), index=False)

    # ---------------- per day ----------------
    pm = du[du["type"] == "pmu"]
    days = pm.groupby("date").agg(
        layout=("layout", lambda s: "".join(sorted(set(map(str, s))))),
        pmus=("pid", lambda s: ",".join(str(x) for x in sorted(set(s)))),
        n_pmu=("pid", "nunique"),
        compl_min=("completeness", "min"), compl_mean=("completeness", "mean"),
        missing_frames=("missing_frames", "sum"), gaps=("gaps", "sum"),
        dup_ts=("dup_ts", "sum"), backwards=("backwards", "sum"),
        pmu_frozen_1s_runs=("frz50", "sum"), pmu_frozen_max=("frz_max", "max"),
    ).reset_index()
    for extra, how in [("gps_unlocked", "sum"), ("lat_p50", "median"), ("lat_p99", "max"), ("f_absdev_max", "max")]:
        if extra in pm:
            days[extra] = pm.groupby("date")[extra].agg(how).values
    # one row per date even when the file layout changes during the day (e.g. 2014-10-04)
    se = du[du["type"] == "se"].groupby("date").agg(hours=("hours", "sum"), frz_max=("frz_max", "max"))
    days["se_hours"] = days["date"].map(se["hours"]).fillna(0).astype(int)
    days["se_frozen_max"] = days["date"].map(se["frz_max"])
    days["config"] = days["layout"] + ":" + days["pmus"]
    days["clean_full"] = (days["compl_min"] >= 0.99)
    days["month"] = days["date"].str[:7]
    days = days.sort_values("date")
    days.to_csv(os.path.join(a.report, "day_summary.csv"), index=False)

    # configuration eras (consecutive days with the same PMU set and layout)
    eras = []
    for cfg, grp in days.groupby((days["config"] != days["config"].shift()).cumsum()):
        eras.append(dict(config=grp["config"].iloc[0], first=grp["date"].iloc[0], last=grp["date"].iloc[-1],
                         days=len(grp), full_days=int(grp["clean_full"].sum())))
    eras = pd.DataFrame(eras)
    eras.to_csv(os.path.join(a.report, "configuration_eras.csv"), index=False)

    month = days.groupby("month").agg(days=("date", "size"), full_days=("clean_full", "sum"),
                                      config=("config", lambda s: "; ".join(sorted(set(s)))),
                                      compl_mean=("compl_mean", "mean"),
                                      pmu_frozen_1s_runs=("pmu_frozen_1s_runs", "sum"),
                                      gaps=("gaps", "sum")).reset_index()
    if "gps_unlocked" in days:
        month["gps_unlocked"] = days.groupby("month")["gps_unlocked"].sum().values
    month.to_csv(os.path.join(a.report, "month_summary.csv"), index=False)

    # ---------------- natural anomaly catalogue (file level) ----------------
    conds = []
    def add(mask, kind):
        if mask is not None and mask.any():
            x = data[mask].copy()
            x["anomaly"] = kind
            conds.append(x)
    add(col(data, "row_frz_runs50", 0).fillna(0) > 0, "all channels frozen >= 1 s")
    add(col(data, "max_gap_ms", 0).fillna(0) >= 1000, "time gap >= 1 s")
    add(col(data, "gps_unlocked", 0).fillna(0) > 0, "GPS unlocked samples")
    add(col(data, "lat_neg", 0).fillna(0) > 0, "negative latency")
    add(col(data, "n_backwards", 0).fillna(0) > 0, "timestamps go backwards")
    add(col(data, "n_dup_ts", 0).fillna(0) > 0, "duplicate timestamps")
    add(col(data, "n_bad_ts", 0).fillna(0) > 0, "frames without a valid timestamp (SOC = 0)")
    fe_path = os.path.join(a.meta, "pass2", "freq_events.parquet")
    transients = pd.DataFrame()
    if os.path.exists(fe_path):  # causes of frequency excursions, from epfl_freq_events.py
        fe = pd.read_parquet(fe_path)
        fk = fe["date"] + "|" + fe["unit"] + "|" + fe["member"]
        cat = (data["date"] + "|" + data["unit"] + "|" + data["member"]).map(dict(zip(fk, fe["category"]))).fillna("")
        add(cat.str.contains("common"), "frequency transient seen by >= 3 PMUs at once (network event)")
        add(cat.str.contains("fault"), "PMU frequency measurement fault (erratic, or pinned near 50 +- 8.33 Hz)")
        add(cat.str.contains("single"), "isolated frequency spikes at one PMU")
        tp = os.path.join(a.meta, "pass2", "freq_common_events.csv")
        if os.path.exists(tp) and os.path.getsize(tp) > 1:
            transients = pd.read_csv(tp)
            transients.to_csv(os.path.join(a.report, "network_transients.csv"), index=False)
    else:
        add(col(data, "f_absdev_max", 0).fillna(0) > 0.2, "frequency > 0.2 Hz from 50 Hz")
    add(col(data, "header_blocks", 1).fillna(1) > 1, "logger restart inside file (repeated header)")
    add(col(data, "segments", 1).fillna(1) > 1, "several signed segments in one file")
    add(col(data, "n_invalid", 0).fillna(0) > 0, "malformed rows")
    add(col(data, "error", None).notna(), "parse error")
    keep = ["anomaly", "date", "hour", "unit", "layout", "n_rows", "row_frz_runs50", "row_frz_max", "max_gap_ms",
            "n_gaps", "missing_frames", "gps_unlocked", "lat_neg", "n_backwards", "n_dup_ts", "f_absdev_max",
            "n_invalid", "error", "member", "archive"]
    anom = pd.concat(conds, ignore_index=True) if conds else pd.DataFrame(columns=keep)
    anom = anom[[c for c in keep if c in anom]].sort_values(["anomaly", "date", "unit", "hour"])
    anom.to_csv(os.path.join(a.report, "natural_anomalies.csv"), index=False)
    anom_sum = anom.groupby("anomaly").agg(files=("member", "size"), days=("date", "nunique"),
                                           units=("unit", lambda s: ",".join(sorted(set(s))))).reset_index()
    ck = mem[mem["type"] == "checkpoint_copy"] if "type" in mem else pd.DataFrame()
    if not ck.empty:  # Jupyter autosave copies found inside archives; pass 1 skips them
        anom_sum = pd.concat([anom_sum, pd.DataFrame([dict(
            anomaly="Jupyter checkpoint copy inside archive (skipped, not data)", files=len(ck),
            days=ck["archive"].nunique(), units="-")])], ignore_index=True)

    # ---------------- per PMU x month profile ----------------
    prof = pd.DataFrame()
    if not ch.empty:
        c = ch[ch["kind"] == "pmu"].copy()
        c["month"] = c["date"].str[:7]
        c["unit"] = "PMU" + c["pid"].astype(int).astype(str)
        w = c.assign(wm=c["mean"] * c["n"])
        prof = w.groupby(["unit", "month", "channel"]).agg(n=("n", "sum"), wm=("wm", "sum"),
                                                          min=("min", "min"), max=("max", "max"),
                                                          zeros=("n_zero", "sum"), nan=("n_nan", "sum"),
                                                          frz50=("frz_runs50", "sum")).reset_index()
        prof["mean"] = prof["wm"] / prof["n"]
        prof = prof.drop(columns="wm")
        prof.to_csv(os.path.join(a.report, "pmu_month_channel_profile.csv"), index=False)

    # ---------------- archives ----------------
    a_stat = arch.groupby("status").size().rename("archives").reset_index() if not arch.empty else pd.DataFrame()
    a_bad = arch[arch["status"] != "ok"][["archive", "status", "error"]] if "error" in arch else \
        arch[arch["status"] != "ok"][["archive", "status"]]

    # ---------------- figures ----------------
    figs = []
    units = sorted(du["unit"].unique(), key=lambda u: (u == "SE", int(u[3:]) if u.startswith("PMU") else 99))
    dates = sorted(du["date"].unique())
    piv = du.pivot_table(index="unit", columns="date", values="completeness", aggfunc="sum").reindex(index=units, columns=dates)
    fig, ax = plt.subplots(figsize=(min(24, 4 + len(dates) * 0.03), 0.45 * len(units) + 1.8))
    im = ax.imshow(np.clip(piv.values, 0, 1.05), aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(units)), units)
    ticks = [i for i, d in enumerate(dates) if i == 0 or d[:7] != dates[i - 1][:7]]
    ax.set_xticks(ticks, [dates[i][:7] for i in ticks], rotation=90, fontsize=7)
    ax.set_title("Share of a full day present, per PMU (SE = state estimator); columns are days with data")
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    p = os.path.join(a.report, "figures", "coverage_heatmap.png"); fig.savefig(p, dpi=130); plt.close(fig); figs.append(p)

    fig, ax = plt.subplots(figsize=(max(6, len(month) * 0.35), 3.2))
    ax.bar(month["month"], month["days"], color="#9db4d0", label="days with data")
    ax.bar(month["month"], month["full_days"], color="#2f5d8c", label="all PMUs >= 99% complete")
    ax.set_ylabel("days"); ax.tick_params(axis="x", rotation=90, labelsize=7); ax.legend(fontsize=8)
    ax.set_title("Days per month")
    fig.tight_layout()
    p = os.path.join(a.report, "figures", "days_per_month.png"); fig.savefig(p, dpi=130); plt.close(fig); figs.append(p)

    if "va_pu_mean" in pm:
        fig, ax = plt.subplots(figsize=(10, 3.4))
        for u, grp in pm.groupby("unit"):
            grp = grp.sort_values("date")
            ax.plot(pd.to_datetime(grp["date"]), grp["va_pu_mean"], ".", ms=3, label=u)
        ax.set_ylabel("phase-A voltage, daily mean (pu of 11,547 V)"); ax.legend(fontsize=7, ncol=4)
        ax.set_title("Voltage level per PMU over time")
        fig.tight_layout()
        p = os.path.join(a.report, "figures", "voltage_level_per_pmu.png"); fig.savefig(p, dpi=130); plt.close(fig); figs.append(p)

    # ---------------- markdown ----------------
    done = int((arch["status"] == "ok").sum()) if not arch.empty else 0
    lines = []
    lines.append("# EPFL PMU archive: data inventory report\n")
    lines.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from pass-1 metadata in `{a.meta}`. "
                 "Regenerated automatically; numbers change while processing is still running.\n")
    lines.append(f"**Processed so far:** {len(arch)} archives ({done} ok), {days.shape[0]} days with PMU data, "
                 f"{int(days['clean_full'].sum())} days where every PMU present has at least 99% of a full day.\n")
    lines.append("Dates of 2014 (layout A) files are local Swiss dates from the file names; later layouts use UTC.\n")
    lines.append("\n## Network configurations over time\n")
    lines.append("`config` = file layout (A Aug-Oct 2014, B Oct 2014-2016, C 2018-2019) and the PMU IDs present.\n\n")
    lines.append(md_table(eras))
    lines.append("\n## Months\n\n" + md_table(month.drop(columns=["config"])))
    lines.append("\n## Natural anomalies (file level, details in `natural_anomalies.csv`)\n\n" + md_table(anom_sum))
    if not transients.empty:
        t = transients.assign(dev=(transients[["f_min", "f_max"]] - 50).abs().max(axis=1))
        t = t.sort_values("dev", ascending=False).drop(columns="dev")
        lines.append(f"\n## Network frequency transients\n\n{len(transients)} events in which at least 3 PMUs "
                     "leave 50 +- 0.2 Hz within 1 s of each other (largest 15 below; all in "
                     "`network_transients.csv`). Seen by the whole feeder at once, they are treated as real "
                     "events, not sensor faults.\n\n" + md_table(t.head(15)))
    lines.append("\n## Archive status\n\n" + md_table(a_stat))
    if not a_bad.empty:
        lines.append("\nArchives not ok:\n\n" + md_table(a_bad.head(40)))
    lines.append("\n## Figures\n\n" + "\n".join(f"![{os.path.basename(p)}](figures/{os.path.basename(p)})" for p in figs))
    lines.append("\n\n## Files\n\n- `day_summary.csv`: one row per day (configuration, completeness, gaps, freezes, GPS, latency)\n"
                 "- `day_unit_coverage.csv`: one row per day and PMU\n- `configuration_eras.csv`\n- `month_summary.csv`\n"
                 "- `natural_anomalies.csv`: every file with a freeze, gap, GPS unlock, clock or parse problem\n"
                 "- `network_transients.csv`: frequency events seen by >= 3 PMUs at once\n"
                 "- `pmu_month_channel_profile.csv`: per PMU, month and channel: mean, min, max, zeros, NaN, freezes\n")
    with open(os.path.join(a.report, "DATA_REPORT.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"report written: {len(arch)} archives, {days.shape[0]} days")


if __name__ == "__main__":
    main()
