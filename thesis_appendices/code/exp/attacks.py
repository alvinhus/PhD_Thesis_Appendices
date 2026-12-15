"""Seeded, non-interactive attack generators for one PMU's [rows, F] block.

RLV and MA reproduce the thesis scripts (Code/RepeatLastValueCreate.py and
Code/MirrorAttacksCreate.py) without input() prompts and with an explicit numpy Generator:

  RLV  For each hour, place runs until `noa` rows are spoofed. A run starts at a random row
       r in 1..180,000 of the hour and has a random length in [l, u]. If the rows left would be
       fewer than l, the run takes all of them. Runs that would cross the end of the hour are
       redrawn. A run is rejected if rows start..start+length (inclusive) touch an earlier run
       (this is exactly the thesis' three-case overlap test). Every row of the run is set to the
       row just before it, so all columns of the PMU freeze, latency included.
  MA   For each hour, choose noa / 25 distinct one-second frames uniformly at random. In each,
       the first 25 rows are reversed and written over the last 25 rows. Only those 25 rows are
       labelled, so NOA = 9,000 is 360 attacked frames per hour (the thesis text says 50 rows per
       injection; the code, which produced the thesis numbers, writes 25).
       With align=False the reversal is placed at any row of the hour instead of on the frame
       grid, keeping the same mechanism and the same number of spoofed rows: the 50-row mirrored
       window then straddles two one-second frames, which is what an attacker who does not know
       the frame boundaries of the detector would produce. Placements are kept at least 50 rows
       apart, as the aligned version is by construction.
  Replay (new) Runs placed like RLV; each run is replaced by the same rows of a donor array
       (the same PMU on an earlier day, i.e. the same time of day), or by the same PMU `lag`
       rows earlier. Timestamps are not features, so their rewrite is implicit.

`cols` restricts the attack to some feature columns (default: all, as in the thesis). Use it
for variants where the attacker cannot control PDC-side fields such as latency.

Every generator returns (attacked copy, row labels uint8, events int64 [n, 2] = start, length).
"""
import numpy as np

HOUR_ROWS = 180_000
FRAME = 50
MA_HALF = 25


def _hours(rows):
    if rows % HOUR_ROWS:
        raise ValueError(f"{rows} rows is not a whole number of hours")
    return rows // HOUR_ROWS


def place_runs(rows, noa, l, u, rng):
    """Thesis placement of non-overlapping runs, `noa` rows per hour. Returns [(start, length)]."""
    if noa <= 0:
        return np.zeros((0, 2), np.int64)
    if l < 1 or u < l:
        raise ValueError("need 1 <= l <= u")
    events = []
    for h in range(_hours(rows)):
        h0 = h * HOUR_ROWS
        occ = np.zeros(HOUR_ROWS + 2, dtype=bool)  # local row index 0..HOUR_ROWS
        remaining = noa
        tries = 0
        while remaining > 0:
            tries += 1
            if tries > 10_000_000:
                raise RuntimeError("cannot place runs: density too high for the run lengths")
            r = int(rng.integers(1, HOUR_ROWS + 1))
            L = int(rng.integers(l, u + 1))
            if remaining - L < l:
                L = remaining
            if r + L > HOUR_ROWS:
                continue
            if occ[r: r + L + 1].any():
                continue
            occ[r: r + L] = True
            events.append((h0 + r, L))
            remaining -= L
    return np.asarray(events, dtype=np.int64)


def _cols(x, cols):
    return slice(None) if cols is None else np.asarray(cols)


def rlv(x, noa, rng, l=50, u=50, cols=None):
    xa = x.copy()
    lab = np.zeros(x.shape[0], dtype=np.uint8)
    ev = place_runs(x.shape[0], noa, l, u, rng)
    c = _cols(x, cols)
    for s, L in ev:  # in placement order, as in the thesis (adjacent runs chain)
        xa[s: s + L, c] = xa[s - 1, c]
        lab[s: s + L] = 1
    return xa, lab, ev


def _unaligned_starts(per_hour, rng):
    """`per_hour` starts in 0 .. HOUR_ROWS - FRAME, at least FRAME apart, uniform over that set."""
    free = HOUR_ROWS - FRAME + 1 - (per_hour - 1) * FRAME
    if free < 1:
        raise ValueError("more unaligned MA injections than fit in an hour")
    pick = np.sort(rng.choice(free, size=per_hour, replace=False))
    return pick + np.arange(per_hour) * FRAME


def mirror(x, noa, rng, cols=None, align=True):
    if noa % MA_HALF:
        raise ValueError("MA needs NOA to be a multiple of 25")
    per_hour = noa // MA_HALF
    fph = HOUR_ROWS // FRAME
    if per_hour > fph:
        raise ValueError("more MA injections than frames in an hour")
    xa = x.copy()
    lab = np.zeros(x.shape[0], dtype=np.uint8)
    starts = []
    for h in range(_hours(x.shape[0])):
        if align:
            f = rng.choice(fph, size=per_hour, replace=False)
            starts.append(h * HOUR_ROWS + np.sort(f) * FRAME)
        else:
            starts.append(h * HOUR_ROWS + _unaligned_starts(per_hour, rng))
    s = np.concatenate(starts) if starts else np.zeros(0, np.int64)
    if s.size:
        src = s[:, None] + np.arange(MA_HALF - 1, -1, -1)[None, :]  # first half, reversed
        dst = s[:, None] + MA_HALF + np.arange(MA_HALF)[None, :]      # second half
        c = _cols(x, cols)
        if cols is None:
            xa[dst] = x[src]
        else:
            xa[dst[..., None], c] = x[src[..., None], c]
        lab[dst.ravel()] = 1
    ev = np.column_stack([s + MA_HALF, np.full(s.size, MA_HALF)]).astype(np.int64)
    return xa, lab, ev


def replay(x, noa, rng, donor=None, lag=None, l=50, u=50, cols=None):
    if (donor is None) == (lag is None):
        raise ValueError("give exactly one of donor (array like x) or lag (rows)")
    if donor is not None and donor.shape != x.shape:
        raise ValueError("donor must have the same shape as x")
    xa = x.copy()
    lab = np.zeros(x.shape[0], dtype=np.uint8)
    ev = place_runs(x.shape[0], noa, l, u, rng)
    if lag is not None:
        ev = ev[ev[:, 0] >= lag]  # the first `lag` rows have nothing to replay
    c = _cols(x, cols)
    for s, L in ev:
        xa[s: s + L, c] = (donor[s: s + L, c] if donor is not None else x[s - lag: s - lag + L, c])
        lab[s: s + L] = 1
    return xa, lab, ev


ATTACKS = {"rlv": rlv, "ma": mirror, "replay": replay}


def seed_for(*parts):
    """Deterministic Generator from a tuple of ints/strings (e.g. seed, attack, NOA, split)."""
    key = []
    for p in parts:
        key.extend(p.encode() if isinstance(p, str) else [int(p)])
    return np.random.default_rng(key)
