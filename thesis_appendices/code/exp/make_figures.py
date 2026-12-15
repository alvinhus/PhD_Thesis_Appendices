#!/usr/bin/env python3
"""Figures for the thesis chapter and the IEEE Access paper (data part).

Writes PDF figures to <thesis>/figures/archive/ and <paper>/figures/:
  coverage.pdf          completeness per PMU and day, configurations marked
  voltage_levels.pdf    daily mean phase-A voltage per PMU (per unit, log scale)
  anomaly_examples.pdf  network transient, measurement fault, frames without time stamp
Run with the system Python: /usr/bin/python3 -I make_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
try:  # only the data figures need pyarrow; the style constants and save() work without it
    import pyarrow.parquet as pq  # noqa: E402
except ImportError:
    pq = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))          # IEEE access 2027
INV = os.path.join(ROOT, "data_inventory")
THESIS = os.path.abspath(os.path.join(ROOT, "..", "LatestUpdatedPHDNovember", "Source", "figures", "archive"))
PAPER = os.path.join(ROOT, "paper", "figures")
PROC = os.environ.get("EPFL_PROCESSED_PMU", "/mnt/16TB/EPFL-PMU/processed/pmu")
META = os.environ.get("EPFL_META", "/mnt/16TB/EPFL-PMU/meta")
INVALID = np.iinfo(np.int64).min

# Fixed categorical order (validated: dataviz validate_palette.js, light, white surface)
PMU_COLOR = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4", 6: "#008300", 10: "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def save(fig, name):
    for d in (THESIS, PAPER):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def coverage():
    du = pd.read_csv(os.path.join(INV, "day_unit_coverage.csv"))
    days = pd.read_csv(os.path.join(INV, "day_summary.csv"), dtype={"pmus": str})
    dates = sorted(days["date"])
    units = ["PMU1", "PMU2", "PMU3", "PMU4", "PMU5", "PMU6", "PMU10", "SE"]
    piv = du.pivot_table(index="unit", columns="date", values="completeness", aggfunc="sum")
    piv = piv.reindex(index=units, columns=dates).clip(0, 1)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(SEQ[1:])
    cmap.set_bad("#ffffff")
    norm = BoundaryNorm([0, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0001], cmap.N)
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    im = ax.imshow(np.ma.masked_invalid(piv.values), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.grid(False)
    ax.set_yticks(range(len(units)), ["PMU 1", "PMU 2", "PMU 3", "PMU 4", "PMU 5", "PMU 6", "PMU 10", "SE"])
    ticks = [i for i, d in enumerate(dates) if i == 0 or d[:7] != dates[i - 1][:7]]
    lab = [dates[i][:7] if (int(dates[i][5:7]) in (1, 4, 7, 10) or i == 0) else "" for i in ticks]
    ax.set_xticks(ticks, lab, rotation=90)
    # configuration boundaries
    cfg = days.sort_values("date")["pmus"].tolist()
    names = {"2,3,4,5,6": "B5", "2,3,4,5": "B4", "1,2,3,4,5,6,10": "C7"}
    start = 0
    for i in range(1, len(cfg) + 1):
        if i == len(cfg) or (cfg[i] != cfg[i - 1] and not (cfg[i] == "2,3,4,5,6" and cfg[i - 1] == "2,3,4,5,6")):
            nm = names.get(cfg[start], "")
            if nm == "B5" and dates[start] >= "2018":
                nm = "C5"
            if i - start > 5:
                ax.text((start + i - 1) / 2, -0.75, nm, ha="center", va="bottom", fontsize=8, color=INK, clip_on=False)
            if i < len(cfg):
                ax.axvline(i - 0.5, color=INK, lw=0.8)
            start = i
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[0, 0.5, 0.9, 0.99, 1.0])
    cb.ax.set_yticklabels(["0", "0.5", "0.9", "0.99", "1"])
    cb.set_label("share of day present", fontsize=7.5)
    cb.outline.set_visible(False)
    ax.set_xlabel("days with PMU data (not calendar days)")
    save(fig, "coverage.pdf")


def voltage_levels():
    du = pd.read_csv(os.path.join(INV, "day_unit_coverage.csv"))
    pm = du[du["type"] == "pmu"].copy()
    pm["d"] = pd.to_datetime(pm["date"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[22, 2.5, 2.5]))
    spans = [("2014-08-01", "2016-06-30"), ("2018-07-25", "2018-09-15"), ("2019-03-10", "2019-05-02")]
    for ax, (a, b) in zip(axes, spans):
        for pid in [1, 2, 3, 4, 5, 6, 10]:
            s = pm[(pm["pid"] == pid) & (pm["d"] >= a) & (pm["d"] <= b)].sort_values("d")
            if s.empty:
                continue
            ax.plot(s["d"], s["va_pu_mean"], "o", ms=2.2, mew=0, color=PMU_COLOR[pid], label=f"PMU {pid}")
        ax.set_yscale("log")
        ax.set_xlim(pd.Timestamp(a), pd.Timestamp(b))
        ax.tick_params(axis="x", rotation=90)
    axes[0].set_ylabel("daily mean $|V_A|$ (pu of 11,547 V)")
    axes[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3], ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "3"])
    axes[0].set_title("2014–2016", loc="left")
    axes[1].set_title("2018", loc="left")
    axes[2].set_title("2019", loc="left")
    import matplotlib.dates as mdates
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for ax in axes[1:]:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.07), markerscale=2.2, handletextpad=0.2)
    # direct labels for the two PMUs that change scale
    axes[1].annotate("PMU 6", (pd.Timestamp("2018-08-20"), 0.151), xytext=(0, 6), textcoords="offset points",
                     ha="center", fontsize=7, color=INK)
    axes[2].annotate("PMU 6", (pd.Timestamp("2019-04-05"), 0.026), xytext=(0, 6), textcoords="offset points",
                     ha="center", fontsize=7, color=INK)
    axes[2].annotate("PMU 10", (pd.Timestamp("2019-04-05"), 2.62), xytext=(0, -11), textcoords="offset points",
                     ha="center", fontsize=7, color=INK)
    fig.tight_layout(w_pad=0.6)
    save(fig, "voltage_levels.pdf")


def read_freq(date, pid, t0, t1, cols=("freq",)):
    out = []
    for f in sorted(glob.glob(os.path.join(PROC, date, f"pmu{pid}__*.parquet"))):
        t = pq.read_table(f, columns=["ts_ms", *cols]).to_pandas()
        t = t[(t["ts_ms"] != INVALID) & (t["ts_ms"] >= t0) & (t["ts_ms"] < t1)]
        out.append(t)
    d = pd.concat(out).sort_values("ts_ms").drop_duplicates("ts_ms") if out else pd.DataFrame()
    return d


def anomaly_examples():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    # (a) network transient 2019-04-16 07:29 UTC
    ax = axes[0]
    t0 = int(pd.Timestamp("2019-04-16 07:28:50", tz="UTC").timestamp() * 1000)
    t1 = int(pd.Timestamp("2019-04-16 07:32:10", tz="UTC").timestamp() * 1000)
    for pid in [1, 2, 3, 4, 5, 6, 10]:
        d = read_freq("2019-04-16", pid, t0, t1)
        if d.empty:
            continue
        x = (d["ts_ms"] - t0) / 1000.0
        ax.plot(x, d["freq"], lw=0.6, color=PMU_COLOR[pid], label=f"PMU {pid}")
    ax.set_title("(a) network transient, 16 Apr 2019", loc="left")
    ax.set_xlabel("seconds after 07:28:50 UTC")
    ax.set_ylabel("frequency (Hz)")
    ax.set_ylim(43, 57)
    ax.legend(ncol=2, loc="upper right", fontsize=6.5, handlelength=1.2, columnspacing=0.8)
    # (b) measurement fault of PMU 6, 2015-08-25
    ax = axes[1]
    t0 = int(pd.Timestamp("2015-08-25 13:00", tz="UTC").timestamp() * 1000)
    t1 = int(pd.Timestamp("2015-08-25 13:30", tz="UTC").timestamp() * 1000)
    for pid in [2, 3, 4, 5, 6]:
        d = read_freq("2015-08-25", pid, t0, t1)
        if d.empty:
            continue
        d = d.iloc[::10]
        x = (d["ts_ms"] - t0) / 60000.0
        ax.plot(x, d["freq"], lw=0.5 if pid == 6 else 0.9, color=PMU_COLOR[pid], label=f"PMU {pid}",
                zorder=1 if pid == 6 else 2)
    ax.set_title("(b) fault of PMU 6, 25 Aug 2015", loc="left")
    ax.set_xlabel("minutes after 13:00 UTC")
    ax.set_ylim(40, 60)
    ax.text(15, 58.8, "PMU 6", fontsize=7, color=INK)
    ax.text(2, 50.8, "PMUs 2–5", fontsize=7, color=INK)
    # (c) frames without a valid time stamp, 2018, per day and PMU
    ax = axes[2]
    fr = []
    for f in glob.glob(os.path.join(META, "members", "2018_*.parquet")):
        s = pq.read_schema(f).names
        fr.append(pq.read_table(f, columns=[c for c in ("type", "pid", "date", "n_bad_ts") if c in s]).to_pandas())
    m = pd.concat(fr)
    m = m[(m["type"] == "pmu") & m["n_bad_ts"].notna()]
    m["pid"] = m["pid"].astype(int)
    g = m.groupby(["date", "pid"])["n_bad_ts"].sum().unstack(fill_value=0).sort_index()
    x = np.arange(len(g))
    bottom = np.zeros(len(g))
    for pid in [2, 3, 4, 5, 6]:
        if pid in g:
            v = g[pid].to_numpy() / 1000.0
            ax.bar(x, v, bottom=bottom, width=0.8, color=PMU_COLOR[pid], label=f"PMU {pid}",
                   edgecolor="#ffffff", linewidth=0.5)
            bottom += v
    ax.set_xticks(x[::3], [d[5:] for d in g.index[::3]], rotation=90)
    ax.set_ylabel("frames without time stamp (thousands)")
    ax.set_title("(c) SOC = 0 frames, 2018", loc="left")
    ax.legend(fontsize=6.5, loc="upper left", handlelength=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "anomaly_examples.pdf")


if __name__ == "__main__":
    coverage()
    voltage_levels()
    anomaly_examples()
