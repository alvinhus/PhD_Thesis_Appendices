#!/usr/bin/env python3
"""
EPFL campus PMU archive, pass 1: inventory, data-quality statistics,
per-minute summaries and compact full-resolution Parquet copies.

Each .tar.gz (daily, or monthly with nested daily archives) is read once as a
stream. Nothing is extracted to disk. Three source layouts are recognised:

  A  2014        PMU_IDn_DATA-DDMonYYYY-HHh.dat.asc, SE_DATA-DDMonYYYY-HHh.dat.asc
                 "[data]" rows; timestamp, arrival-time, ...; hour label in local time
  B  2015-2016   YYYY-MM-DD_HHh_UTC_PMUIDn.txt, YYYY-MM-DD_HHh_UTC_SE.txt
                 "[d]" rows; GPS-locked?, timestamp, delay-at-arrival, ...
  C  2019        YYYY-MM-DD_HHh_UTC_PMUIDnn.txt
                 plain rows; SOC [s], FRACSEC [ms], GPS Locked, Latency [s], ...

Anything else is listed in the inventory, never guessed.

Outputs under --out:
  processed/<kind>/<YYYY-MM-DD>/<kind><id>__<archive-tag>.parquet   full resolution
  meta/archives/<archive-tag>.json      one record per archive (resume marker)
  meta/members/<archive-tag>.parquet    one row per file inside the archive
  meta/chanstats/<archive-tag>.parquet  per file x channel statistics
  meta/minute/<archive-tag>.parquet     per file x minute summaries
  meta/index_html/<archive-tag>.html    the server index page shipped in each day
  meta/other/                           small non-data files (e.g. CFG.dat)
  meta/logs/, meta/progress.json

Create the file <out>/STOP to finish running archives and exit.
"""
import argparse
import concurrent.futures as cf
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

BASE_V = 11547.0054  # 20 kV / sqrt(3), from CFG.dat
MIN_VALID_EPOCH_S = 946684800  # 2000-01-01; earlier timestamps (SOC = 0 frames) are invalid
MON = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

RX_A_PMU = re.compile(r"PMU_ID(\d+)_DATA-(\d{2})([A-Za-z]{3})(\d{4})-(\d{2})h")
RX_A_SE = re.compile(r"SE_DATA-(\d{2})([A-Za-z]{3})(\d{4})-(\d{2})h")
RX_BC = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})h_UTC_(?:PMUID(\d+)|(SE))")

RX_PH1 = re.compile(r"phase([abc])\.(voltage|current)\.(magnitude|angle)")
RX_PH2 = re.compile(r"(mag|phase) ([vi])([abc])(\d*)")
RX_SE_M = re.compile(r"voltage\.magn\.(\d+)\.([abc])")
RX_SE_A = re.compile(r"phase\.angle\.(\d+)\.([abc])")


# --------------------------------------------------------------------------
# name parsing
# --------------------------------------------------------------------------
def classify(name):
    """Return dict(kind, id, date, hour, name_tz) or None for non-data files."""
    base = os.path.basename(name)
    m = RX_A_PMU.search(base)
    if m:
        pid, d, mon, y, h = m.groups()
        return dict(kind="pmu", id=int(pid), date=f"{y}-{MON[mon.lower()]:02d}-{d}",
                    hour=int(h), name_tz="local")
    m = RX_A_SE.search(base)
    if m:
        d, mon, y, h = m.groups()
        return dict(kind="se", id=0, date=f"{y}-{MON[mon.lower()]:02d}-{d}",
                    hour=int(h), name_tz="local")
    m = RX_BC.search(base)
    if m:
        y, mo, d, h, pid, se = m.groups()
        return dict(kind="se" if se else "pmu", id=0 if se else int(pid),
                    date=f"{y}-{mo}-{d}", hour=int(h), name_tz="UTC")
    return None


def canon(raw):
    n = raw.strip().lower()
    simple = {
        "timestamp": "ts", "arrival-time": "arrival", "delay-at-arrival": "latency",
        "latency [s]": "latency", "gps-locked?": "gps", "gps locked": "gps",
        "soc [s]": "soc", "fracsec [ms]": "fracsec", "frequency": "freq",
        "frequency [hz]": "freq", "rocof": "rocof", "rocof [hz/s]": "rocof",
    }
    if n in simple:
        return simple[n]
    m = RX_PH1.fullmatch(n)
    if m:
        p, q, k = m.groups()
        return f"{'v' if q == 'voltage' else 'i'}{p}_{'mag' if k == 'magnitude' else 'ang'}"
    m = RX_PH2.match(n)
    if m:
        k, q, p, num = m.groups()
        suf = "" if num in ("", "1") else num
        return f"{q}{p}{suf}_{'mag' if k == 'mag' else 'ang'}"
    m = RX_SE_M.fullmatch(n)
    if m:
        return f"n{m.group(1)}{m.group(2)}_vmag"
    m = RX_SE_A.fullmatch(n)
    if m:
        return f"n{m.group(1)}{m.group(2)}_vang"
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_") or "col"


# --------------------------------------------------------------------------
# content parsing
# --------------------------------------------------------------------------
def parse_text(data):
    """Parse one PMU/SE text file. Returns (layout, dict name->np.array, info)."""
    info = {"n_invalid": 0, "invalid_samples": []}
    sig = data.rfind(b"\n-----BEGIN PGP SIGNATURE-----")
    end = sig if sig >= 0 else len(data)
    info["pgp_signed"] = data.startswith(b"-----BEGIN PGP SIGNED MESSAGE-----")
    info["pgp_signature"] = sig >= 0

    h = data.find(b"[column_data_names]")
    if h >= 0:
        eol = data.find(b"\n", h)
        names = [x.decode("latin-1").strip() for x in data[h:eol].rstrip(b"\r").split(b"\t")[1:]]
        starts = [p for p in (data.find(b"\n[d]\t", eol), data.find(b"\n[data]\t", eol)) if p >= 0]
        if not starts:
            return "bracket", {}, dict(info, names=names, note="no data rows")
        p = min(starts) + 1
        prefix = b"[d]\t" if data.startswith(b"[d]\t", p) else b"[data]\t"
        block = data[p:end].replace(prefix, b"")
        layout = "A" if prefix == b"[data]\t" else "B"
    else:
        h = data.find(b"SOC [s]")
        if h < 0:
            head = data[:600].decode("latin-1", "replace")
            return "unknown", {}, dict(info, header_sample=head)
        eol = data.find(b"\n", h)
        names = [x.decode("latin-1").strip() for x in data[h:eol].rstrip(b"\r").split(b"\t")]
        block = data[eol + 1:end]
        layout = "C"

    block = block.replace(b"\r", b"")
    # Some hourly files are several PGP-signed segments joined together (logger
    # restarts). Drop the repeated signature/header lines and count segments.
    info["segments"] = data.count(b"-----BEGIN PGP SIGNED MESSAGE-----")
    info["header_blocks"] = data.count(b"[column_data_names]") if layout in ("A", "B") else data.count(b"SOC [s]")
    if info["segments"] > 1 or info["header_blocks"] > 1 or b"-----BEGIN PGP" in block:
        keep, dropped = [], 0
        for ln in block.split(b"\n"):
            st_ = ln.lstrip()
            if not st_:
                continue
            if (st_.startswith((b"-----", b"Hash:", b"Version:", b"[")) or b"\t" not in ln
                    or (layout == "C" and st_[:1].isalpha())):
                dropped += 1
                continue
            keep.append(ln)
        info["header_lines_dropped"] = dropped
        block = b"\n".join(keep)
    if not block.strip():
        return layout, {}, dict(info, names=names, note="header but no data rows")
    first = block.lstrip(b"\n").split(b"\n", 1)[0]
    nf = first.count(b"\t") + 1 if first else len(names)
    cols = [f"c{i}" for i in range(max(nf, len(names)))]

    # per-column type from the first data row: text fields (e.g. the list of PMUs
    # used by the 2014 state estimator, "2 3 4 5 6") stay text
    ftypes = []
    for tok in (first.split(b"\t") if first else []):
        t = tok.strip()
        try:
            float(t)
            ftypes.append("f")
        except ValueError:
            ftypes.append("f" if t == b"" else "s")
    ftypes += ["f"] * (len(cols) - len(ftypes))
    for i, nm in enumerate(names):
        if canon(nm) == "id_pmu_used":
            ftypes[i] = "s"
    uline = None
    for tag in (b"[column_data_units]", b"[column_data_magnitudes]"):
        u = data.find(tag)
        if u >= 0:
            uline = data[u:data.find(b"\n", u)].rstrip(b"\r").split(b"\t")[1:]
            break
    info["units"] = "|".join(x.decode("latin-1").strip() for x in uline) if uline else ""

    def on_invalid(row):
        info["n_invalid"] += 1
        if len(info["invalid_samples"]) < 3:
            info["invalid_samples"].append(row.text[:200])
        return "skip"

    ro = pacsv.ReadOptions(column_names=cols, use_threads=False, block_size=1 << 26)
    po = pacsv.ParseOptions(delimiter="\t", invalid_row_handler=on_invalid)
    try:
        co = pacsv.ConvertOptions(column_types={c: (pa.string() if ftypes[i] == "s" else pa.float64())
                                                for i, c in enumerate(cols)})
        tab = pacsv.read_csv(io.BytesIO(block), read_options=ro, parse_options=po, convert_options=co)
        arrays = {}
        for i, c in enumerate(cols):
            col = tab.column(c)
            if ftypes[i] == "s":
                arrays[c] = np.asarray(col.to_pylist(), dtype=object)
            else:
                arrays[c] = col.to_numpy(zero_copy_only=False).astype(np.float64)
    except pa.ArrowInvalid:
        import pandas as pd  # rare path: non-numeric tokens
        info["n_invalid"] = 0
        co = pacsv.ConvertOptions(column_types={c: pa.string() for c in cols})
        tab = pacsv.read_csv(io.BytesIO(block), read_options=ro, parse_options=po, convert_options=co)
        arrays = {}
        info["coerced"] = 0
        for c in cols:
            s = tab.column(c).to_pandas()
            v = pd.to_numeric(s, errors="coerce")
            info["coerced"] += int(v.isna().sum() - s.isna().sum())
            arrays[c] = v.to_numpy(np.float64)

    out = {}
    info["text_cols"] = {}
    for i, c in enumerate(cols):
        key = canon(names[i]) if i < len(names) else f"extra{i}"
        if arrays[c].dtype == object:
            vals, cnt = np.unique(arrays[c].astype(str), return_counts=True)
            top = sorted(zip(cnt.tolist(), vals.tolist()), reverse=True)[:12]
            info["text_cols"][key] = {v: n for n, v in top}
        elif i >= len(names) and np.all(np.isnan(arrays[c])):
            continue  # empty trailing column from a trailing tab
        while key in out:
            key += "_dup"
        out[key] = arrays[c]
    info["names"] = names
    return layout, out, info


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def runs(eq):
    """eq[i] is True when x[i+1] == x[i]. Returns (#runs>=5 values, #runs>=50, max run, frozen samples)."""
    if eq.size == 0 or not eq.any():
        return 0, 0, 1 if eq.size else 0, 0
    d = np.diff(np.concatenate(([0], eq.astype(np.int8), [0])))
    L = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return int((L >= 4).sum()), int((L >= 49).sum()), int(L.max() + 1), int(L.sum())


def time_axis(cols):
    if "ts" in cols:
        ts = cols["ts"]
    elif "soc" in cols and "fracsec" in cols:
        ts = cols["soc"] + cols["fracsec"] / 1000.0
    else:
        return None
    # Layout C sends empty frames with SOC = 0 (1970) while the PMU has no time lock; they are
    # treated as frames without a timestamp so they do not show up as 48-year gaps.
    good = np.isfinite(ts) & (ts > MIN_VALID_EPOCH_S)
    out = np.full(ts.shape, np.iinfo(np.int64).min, dtype=np.int64)
    out[good] = np.rint(ts[good] * 1000.0).astype(np.int64)
    return out


def signal_names(cols, kind):
    if kind == "se":
        return [k for k in cols if k.startswith("n") and (k.endswith("_vmag") or k.endswith("_vang"))]
    order = ["freq", "rocof"] + [f"{q}{p}_{t}" for p in "abc" for q in "vi" for t in ("mag", "ang")]
    rest = [k for k in cols if re.fullmatch(r"[vi][abc]\d*_(mag|ang)", k) and k not in order]
    return [k for k in order if k in cols] + rest


def file_stats(cols, kind, ts_ms):
    st = {}
    n = len(ts_ms) if ts_ms is not None else (len(next(iter(cols.values()))) if cols else 0)
    st["n_rows"] = int(n)
    if ts_ms is None or n == 0:
        return st, [], None
    valid = ts_ms != np.iinfo(np.int64).min
    st["n_bad_ts"] = int((~valid).sum())
    t = ts_ms[valid]
    if t.size:
        st["t_first_ms"], st["t_last_ms"] = int(t[0]), int(t[-1])
        st["t_min_ms"], st["t_max_ms"] = int(t.min()), int(t.max())
    if t.size > 1:
        dt = np.diff(t)
        pos = dt[dt > 0]
        modal = int(np.bincount(np.clip(pos, 0, 1000)).argmax()) if pos.size else 0
        st["dt_modal_ms"] = modal
        st["n_dup_ts"] = int((dt == 0).sum())
        st["n_backwards"] = int((dt < 0).sum())
        if modal > 0:
            gap = dt > 1.5 * modal
            st["n_gaps"] = int(gap.sum())
            st["missing_frames"] = int(np.rint(dt[gap] / modal).sum() - gap.sum()) if gap.any() else 0
            st["max_gap_ms"] = int(dt.max())
            st["n_off_grid"] = int(((dt > 0) & (dt % modal != 0)).sum())
    if "gps" in cols:
        g = cols["gps"]
        st["gps_unlocked"] = int((g == 0).sum())
        st["gps_nan"] = int(np.isnan(g).sum())
    lat = None
    if "latency" in cols:
        lat = cols["latency"]
    elif "arrival" in cols and "ts" in cols:
        lat = cols["arrival"] - cols["ts"]
    if lat is not None:
        lf = lat[np.isfinite(lat)]
        if lf.size:
            st["lat_min"], st["lat_p50"], st["lat_p99"], st["lat_max"] = (
                float(lf.min()), float(np.median(lf)), float(np.percentile(lf, 99)), float(lf.max()))
            st["lat_neg"] = int((lf < 0).sum())

    sig = signal_names(cols, kind)
    chan = []
    eq_all = None
    for k in sig:
        x = cols[k]
        fin = np.isfinite(x)
        xf = x[fin]
        eq = x[1:] == x[:-1]
        r5, r50, rmax, rsum = runs(eq)
        chan.append(dict(channel=k, n=int(x.size), n_nan=int((~fin).sum()),
                         n_zero=int((xf == 0).sum()),
                         mean=float(xf.mean()) if xf.size else np.nan,
                         std=float(xf.std()) if xf.size else np.nan,
                         min=float(xf.min()) if xf.size else np.nan,
                         max=float(xf.max()) if xf.size else np.nan,
                         p01=float(np.percentile(xf, 1)) if xf.size else np.nan,
                         p99=float(np.percentile(xf, 99)) if xf.size else np.nan,
                         frz_runs5=r5, frz_runs50=r50, frz_max=rmax, frz_samples=rsum))
        eq_all = eq if eq_all is None else (eq_all & eq)
    if eq_all is not None:
        r5, r50, rmax, rsum = runs(eq_all)
        st.update(row_frz_runs5=r5, row_frz_runs50=r50, row_frz_max=rmax, row_frz_samples=rsum)
        r250 = 0
        if eq_all.any():
            d = np.diff(np.concatenate(([0], eq_all.astype(np.int8), [0])))
            L = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
            r250 = int((L >= 249).sum())
        st["row_frz_runs250"] = r250
    if "freq" in cols:
        f = cols["freq"][np.isfinite(cols["freq"])]
        if f.size:
            st["f_absdev_max"] = float(np.abs(f - 50.0).max())
            st["f_n_dev_0p1"] = int((np.abs(f - 50.0) > 0.1).sum())
            st["f_mean"] = float(f.mean())
    if "rocof" in cols:
        r = cols["rocof"][np.isfinite(cols["rocof"])]
        if r.size:
            st["rocof_absmax"] = float(np.abs(r).max())
    for p in "abc":
        k = f"v{p}_mag"
        if k in cols:
            v = cols[k][np.isfinite(cols[k])]
            if v.size:
                st[f"v{p}_pu_mean"] = float(v.mean() / BASE_V)
    return st, chan, eq_all


def minute_summary(cols, kind, ts_ms, eq_all_rows=None):
    valid = ts_ms != np.iinfo(np.int64).min
    if not valid.any():
        return None
    t = ts_ms[valid]
    m = t // 60000
    order = np.argsort(m, kind="stable")
    ms = m[order]
    uniq, start = np.unique(ms, return_index=True)
    cnt = np.diff(np.append(start, ms.size))
    out = {"minute_ms": uniq * 60000, "n": cnt.astype(np.int32)}

    def agg(x, name, how=("mean", "min", "max")):
        xv = x[valid][order]
        bad = ~np.isfinite(xv)
        if "mean" in how:
            s = np.add.reduceat(np.where(bad, 0.0, xv), start)
            c = np.add.reduceat((~bad).astype(np.int64), start)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{name}_mean"] = (s / c).astype(np.float32)
        if "min" in how:
            out[f"{name}_min"] = np.fmin.reduceat(np.where(bad, np.inf, xv), start).astype(np.float32)
        if "max" in how:
            out[f"{name}_max"] = np.fmax.reduceat(np.where(bad, -np.inf, xv), start).astype(np.float32)

    if kind == "pmu":
        if "freq" in cols:
            agg(cols["freq"], "freq")
        if "rocof" in cols:
            agg(np.abs(cols["rocof"]), "absrocof", ("max",))
        for p in "abc":
            if f"v{p}_mag" in cols:
                agg(cols[f"v{p}_mag"], f"v{p}")
            if f"i{p}_mag" in cols:
                agg(cols[f"i{p}_mag"], f"i{p}", ("mean", "max"))
        if "latency" in cols:
            agg(cols["latency"], "lat", ("mean", "max"))
        elif "arrival" in cols and "ts" in cols:
            agg(cols["arrival"] - cols["ts"], "lat", ("mean", "max"))
        if "gps" in cols:
            g = (cols["gps"] == 0).astype(np.float64)
            out["gps_unlocked"] = np.add.reduceat(g[valid][order], start).astype(np.int32)
    else:
        for k in cols:
            if k.endswith("a_vmag"):
                agg(cols[k], k, ("mean",))
    if eq_all_rows is not None:
        e = np.concatenate(([False], eq_all_rows)).astype(np.int32)
        out["frozen_rows"] = np.add.reduceat(e[valid][order], start).astype(np.int32)
    return out


# --------------------------------------------------------------------------
# archive processing
# --------------------------------------------------------------------------
def tag_of(rel):
    return re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_")


class Writers:
    def __init__(self, out_root, tag):
        self.root, self.tag, self.w, self.bytes = out_root, tag, {}, 0

    def write(self, kind, pid, date, table):
        sigt = ",".join(f"{f.name}:{f.type}" for f in table.schema)
        key = (kind, pid, date, sigt)
        if key not in self.w:
            same = [k for k in self.w if k[:3] == (kind, pid, date)]
            suffix = f"_v{len(same) + 1}" if same else ""
            d = os.path.join(self.root, "processed", kind, date)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{kind}{pid}__{self.tag}{suffix}.parquet")
            floats = [f.name for f in table.schema if pa.types.is_floating(f.type)]
            self.w[key] = (pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=3,
                                            use_dictionary=False, use_byte_stream_split=floats), path)
        self.w[key][0].write_table(table)

    def close(self):
        for wr, path in self.w.values():
            wr.close()
            self.bytes += os.path.getsize(path)
        self.w = {}


def to_table(cols, ts_ms):
    fields, arrays = [], []
    fields.append(pa.field("ts_ms", pa.int64()))
    arrays.append(pa.array(ts_ms))
    for k, x in cols.items():
        if k in ("ts", "soc", "fracsec"):
            continue
        if x.dtype == object:
            fields.append(pa.field(k, pa.string()))
            arrays.append(pa.array([None if v is None else str(v) for v in x], pa.string()))
            continue
        if k == "gps":
            g = np.where(np.isfinite(x), x, -1).astype(np.int8)
            fields.append(pa.field("gps", pa.int8()))
            arrays.append(pa.array(g))
            continue
        fields.append(pa.field(k, pa.float32()))
        arrays.append(pa.array(x.astype(np.float32)))
    if "arrival" in cols and "ts" in cols and "latency" not in cols:
        fields.append(pa.field("latency", pa.float32()))
        arrays.append(pa.array((cols["arrival"] - cols["ts"]).astype(np.float32)))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def process_stream(fobj, rel, tag, out_root, acc, writers):
    """Iterate one tar stream; recurse into nested .tar.gz members."""
    with tarfile.open(fileobj=fobj, mode="r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            name, base = mem.name, os.path.basename(mem.name)
            rec = dict(archive=rel, member=name, size=int(mem.size), mtime=int(mem.mtime))
            try:
                if base.endswith((".tar.gz", ".tgz")):
                    sub = tf.extractfile(mem)
                    sub_rel = f"{rel}::{name}"
                    sub_w = Writers(out_root, tag_of(sub_rel))
                    try:
                        process_stream(sub, sub_rel, tag_of(sub_rel), out_root, acc, sub_w)
                    finally:
                        sub_w.close()
                        acc["bytes_out"] += sub_w.bytes
                    rec["type"] = "nested_archive"
                    acc["members"].append(rec)
                    continue
                if base == "index.html" or base.endswith(".html"):
                    data = tf.extractfile(mem).read()
                    d = os.path.join(out_root, "meta", "index_html")
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, f"{tag_of(rel)}__{tag_of(name)}.html"), "wb") as fh:
                        fh.write(data)
                    rec["type"] = "index_html"
                    acc["members"].append(rec)
                    continue
                if "/.ipynb_checkpoints/" in f"/{name}" or base.endswith("-checkpoint.txt"):
                    rec["type"] = "checkpoint_copy"  # Jupyter autosave copy of another member: not data
                    acc["members"].append(rec)
                    continue
                cl = classify(name)
                if cl is None:
                    rec["type"] = "other"
                    if mem.size <= (1 << 20):
                        data = tf.extractfile(mem).read()
                        d = os.path.join(out_root, "meta", "other", tag_of(rel))
                        os.makedirs(d, exist_ok=True)
                        with open(os.path.join(d, tag_of(name)), "wb") as fh:
                            fh.write(data)
                    acc["members"].append(rec)
                    continue
                t0 = time.time()
                data = tf.extractfile(mem).read()
                layout, cols, info = parse_text(data)
                del data
                rec.update(type=cl["kind"], pid=cl["id"], date=cl["date"], hour=cl["hour"],
                           name_tz=cl["name_tz"], layout=layout, n_invalid=info.get("n_invalid", 0),
                           pgp_signed=info.get("pgp_signed"), pgp_signature=info.get("pgp_signature"),
                           columns="|".join(info.get("names", [])),
                           note=info.get("note") or info.get("header_sample", "")[:300],
                           invalid_samples=" || ".join(info.get("invalid_samples", [])),
                           coerced=info.get("coerced", 0), units=info.get("units", ""),
                           segments=info.get("segments"), header_blocks=info.get("header_blocks"), header_lines_dropped=info.get("header_lines_dropped", 0),
                           text_cols=json.dumps(info.get("text_cols", {})))
                ts_ms = time_axis(cols) if cols else None
                st, chan, eq_all = file_stats(cols, cl["kind"], ts_ms)
                rec.update(st)
                for c in chan:
                    c.update(archive=rel, member=name, kind=cl["kind"], pid=cl["id"], date=cl["date"], hour=cl["hour"])
                acc["chan"].extend(chan)
                if ts_ms is not None and len(ts_ms):
                    ms = minute_summary(cols, cl["kind"], ts_ms, eq_all)
                    if ms is not None:
                        ms_t = pa.table(ms)
                        n = ms_t.num_rows
                        ms_t = ms_t.append_column("member", pa.array([name] * n))
                        ms_t = ms_t.append_column("kind", pa.array([cl["kind"]] * n))
                        ms_t = ms_t.append_column("pid", pa.array([cl["id"]] * n, pa.int16()))
                        acc["minute"].append(ms_t)
                    writers.write(cl["kind"], cl["id"], cl["date"], to_table(cols, ts_ms))
                rec["parse_s"] = round(time.time() - t0, 3)
                acc["counts"][cl["kind"]] = acc["counts"].get(cl["kind"], 0) + 1
            except (tarfile.TarError, EOFError, zlib.error, OSError):
                raise
            except Exception as e:  # parse problem in one member: record and continue
                rec["error"] = f"{type(e).__name__}: {e}"[:500]
                acc["errors"] += 1
            acc["members"].append(rec)


def process_archive(src_root, rel, out_root):
    path = os.path.join(src_root, rel)
    tag = tag_of(rel)
    t0 = time.time()
    st = os.stat(path)
    acc = dict(members=[], chan=[], minute=[], counts={}, errors=0, bytes_out=0)
    result = dict(archive=rel, tag=tag, src_size=st.st_size, src_mtime=int(st.st_mtime),
                  started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    writers = Writers(out_root, tag)
    status = "ok"
    try:
        with open(path, "rb", buffering=1 << 22) as fh:
            process_stream(fh, rel, tag, out_root, acc, writers)
    except (tarfile.TarError, EOFError, zlib.error, OSError) as e:
        status = "stream_error"
        result["error"] = f"{type(e).__name__}: {e}"[:500]
    except Exception as e:
        status = "crash"
        result["error"] = traceback.format_exc()[-1500:]
    finally:
        writers.close()
        acc["bytes_out"] += writers.bytes
    n_data = sum(acc["counts"].values())
    if status == "ok" and n_data == 0:
        status = "empty"
    meta = os.path.join(out_root, "meta")
    for sub in ("members", "chanstats", "minute", "archives"):
        os.makedirs(os.path.join(meta, sub), exist_ok=True)
    if acc["members"]:
        keys = sorted({k for r in acc["members"] for k in r})
        cols = {k: [r.get(k) for r in acc["members"]] for k in keys}
        pq.write_table(pa.table({k: pa.array(v, from_pandas=True) for k, v in cols.items()}),
                       os.path.join(meta, "members", f"{tag}.parquet"), compression="zstd")
    if acc["chan"]:
        keys = sorted({k for r in acc["chan"] for k in r})
        pq.write_table(pa.table({k: pa.array([r.get(k) for r in acc["chan"]], from_pandas=True) for k in keys}),
                       os.path.join(meta, "chanstats", f"{tag}.parquet"), compression="zstd")
    if acc["minute"]:
        t = pa.concat_tables(acc["minute"], promote_options="permissive")
        pq.write_table(t, os.path.join(meta, "minute", f"{tag}.parquet"), compression="zstd")
    result.update(status=status, n_members=len(acc["members"]), counts=acc["counts"],
                  member_errors=acc["errors"], bytes_out=acc["bytes_out"],
                  elapsed_s=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmp = os.path.join(meta, "archives", f"{tag}.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(result, fh, indent=1)
    os.replace(tmp, os.path.join(meta, "archives", f"{tag}.json"))
    return result


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def completed_with_stall(futs, stall_s):
    """Yield futures as they finish; raise TimeoutError if none finishes for stall_s seconds."""
    rem = set(futs)
    while rem:
        done, rem = cf.wait(rem, timeout=stall_s, return_when=cf.FIRST_COMPLETED)
        if not done:
            raise cf.TimeoutError()
        for f in done:
            if not f.cancelled():
                yield f


def dropbox_ok(path):
    try:
        r = subprocess.run(["dropbox", "filestatus", path], capture_output=True, text=True, timeout=30)
        return "up to date" in r.stdout
    except Exception:
        return None


def dropbox_idle(path=None):
    """True when Dropbox has finished syncing `path` (or everything, if no path)."""
    try:
        if path:
            r = subprocess.run(["dropbox", "filestatus", path], capture_output=True, text=True, timeout=30)
            return "up to date" in r.stdout
        r = subprocess.run(["dropbox", "status"], capture_output=True, text=True, timeout=30)
        return "Up to date" in r.stdout
    except Exception:
        return None


def discover(src_root, out_root, log):
    todo, others = [], []
    for dp, dn, fn in os.walk(src_root):
        dn[:] = sorted(d for d in dn if not d.startswith("."))
        for f in sorted(fn):
            rel = os.path.relpath(os.path.join(dp, f), src_root)
            if f.endswith((".tar.gz", ".tgz")):
                todo.append(rel)
            elif not f.startswith("."):
                others.append(rel)
    pending = []
    for rel in todo:
        mk = os.path.join(out_root, "meta", "archives", f"{tag_of(rel)}.json")
        st = os.stat(os.path.join(src_root, rel))
        if os.path.exists(mk):
            try:
                with open(mk) as fh:
                    m = json.load(fh)
                if m.get("src_size") == st.st_size and m.get("status") in ("ok", "empty", "stream_error", "crash"):  # crash: listed in the report, not retried forever
                    continue
            except Exception:
                pass
        pending.append((rel, st.st_size))
    od = os.path.join(out_root, "meta", "other_files")
    for rel in others:
        dst = os.path.join(od, rel)
        if not os.path.exists(dst) and os.path.getsize(os.path.join(src_root, rel)) <= (1 << 22):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(src_root, rel), dst)
            log.info("copied small file %s", rel)
    # daily archives first (small to large); monthly bundles last
    pending.sort(key=lambda x: (x[1] > 20e9, x[0]))
    return pending, len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default=None, help="process just this archive (relative path) and exit")
    ap.add_argument("--loop", action="store_true", help="keep scanning until Dropbox is idle")
    ap.add_argument("--poll", type=int, default=600)
    ap.add_argument("--max-hours", type=float, default=36)
    ap.add_argument("--no-dropbox-check", action="store_true", help="for tests outside the Dropbox folder")
    ap.add_argument("--stall-s", type=int, default=7200, help="restart the pool if nothing finishes for this long")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "meta", "logs"), exist_ok=True)
    logf = os.path.join(a.out, "meta", "logs", time.strftime("pass1_%Y%m%d_%H%M%S.log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logf), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger()

    if a.only:
        r = process_archive(a.src, a.only, a.out)
        log.info(json.dumps(r))
        return

    t_start = time.time()
    done_n, done_bytes, deferred_seen = 0, 0, set()
    stop = os.path.join(a.out, "STOP")
    while True:
        ex = cf.ProcessPoolExecutor(max_workers=a.workers)
        if True:
            pending, total = discover(a.src, a.out, log)
            ready = []
            for rel, size in pending:
                ok = True if a.no_dropbox_check else dropbox_ok(os.path.join(a.src, rel))
                if ok is False:
                    deferred_seen.add(rel)
                    continue
                ready.append((rel, size))
            log.info("scan: %d archives found, %d pending, %d ready", total, len(pending), len(ready))
            futs = {ex.submit(process_archive, a.src, rel, a.out): (rel, size) for rel, size in ready}
            stalled = False
            try:
                for f in completed_with_stall(futs, a.stall_s):
                    rel, size = futs[f]
                    try:
                        r = f.result()
                        done_n += 1
                        done_bytes += size
                        rate = done_bytes / max(time.time() - t_start, 1) / 1e6
                        log.info("done %-45s %-12s %5.0fs in=%.2fGB out=%.2fGB counts=%s err=%s rate=%.0fMB/s",
                                 rel, r["status"], r["elapsed_s"], size / 1e9, r["bytes_out"] / 1e9,
                                 r["counts"], r["member_errors"], rate)
                    except Exception:
                        log.error("FAILED %s\n%s", rel, traceback.format_exc())
                    with open(os.path.join(a.out, "meta", "progress.json"), "w") as fh:
                        json.dump(dict(updated=time.strftime("%Y-%m-%dT%H:%M:%S"), done_this_run=done_n,
                                       gb_in_this_run=round(done_bytes / 1e9, 1),
                                       archives_found=total, pending_at_scan=len(pending)), fh, indent=1)
                    if os.path.exists(stop):
                        for g in futs:
                            g.cancel()
            except cf.TimeoutError:
                stalled = True
                log.error("no archive finished for %d s: restarting the worker pool", a.stall_s)
            except cf.process.BrokenProcessPool:
                stalled = True
                log.error("worker pool broke: restarting it\n%s", traceback.format_exc())
            if stalled:
                for pr in list(getattr(ex, "_processes", {}).values()):
                    try:
                        pr.kill()
                    except Exception:
                        pass
                ex.shutdown(wait=False, cancel_futures=True)
            else:
                ex.shutdown(wait=True)
            if os.path.exists(stop):
                log.info("STOP file found, exiting")
                break
            if not a.loop:
                break
            if not ready:
                idle = dropbox_idle(a.src)
                if idle and not pending:
                    log.info("Dropbox idle and nothing pending: finished")
                    break
                if time.time() - t_start > a.max_hours * 3600:
                    log.info("max-hours reached")
                    break
                time.sleep(a.poll)
    open(os.path.join(a.out, "meta", "PASS1_FINISHED"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S\n"))


if __name__ == "__main__":
    main()
