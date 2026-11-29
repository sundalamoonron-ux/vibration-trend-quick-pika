#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {timestamps, values} from MAKEFUN_INPUT_DIR/*.in and
writes one JSON line {label, onset_time} to MAKEFUN_OUTPUT_DIR/*.out.

Method (stdlib only):
  1. Split inactive "floor" readings from active ones via the largest
     multiplicative gap in the sorted values (floor is a tight low band).
  2. Rules A/B: <15 active readings, or active span <14 days -> insufficient.
  3. Best single split on log values (median difference) finds a sustained
     upward departure; onset refined with a CUSUM walk around the split.
  4. Post-onset shape decides sustained_rise / step_stable / spike_recovery.
  5. No sustained departure -> spike scan, then rule-C tail check, else
     no_change.
"""
import json
import math
import os
import sys
from collections import Counter

CHANGE_LOG = 0.17      # min log median shift for a sustained departure
SPIKE_ELEV = 0.25      # log elevation over baseline for a spike reading
SPIKE_MED = 0.35       # min log median elevation of a spike run
TAIL_ELEV = 0.35       # min log median elevation of a rule-C tail


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def active_mask(v):
    """True for active readings. Floor readings form a tight low band
    separated from active values by a large multiplicative gap."""
    s = sorted(v)
    n = len(s)
    if n < 4:
        return [True] * n
    m = med(s)
    um = med(s[n // 2:])
    p90 = s[int(0.9 * (n - 1))]
    best = None
    for ref in (m, um, p90):
        lim = 0.5 * ref
        for i in range(1, n - 1):
            if s[i] < lim and s[i + 1] > s[i]:
                r = s[i + 1] / s[i]
                if best is None or r > best[0]:
                    best = (r, i)
    if best is None:
        return [True] * n
    r, i = best
    if r < 1.5:
        return [True] * n
    # Floor is a tight low band (dev data: <= ~0.12, outliers to 0.2).
    # A huge gap is strong evidence even a bit higher; exact repeats in the
    # lower cluster are a floor signature (active values rarely repeat).
    if s[i] > 0.30:
        return [True] * n
    if s[i] > 0.15 and r < 4.0:
        mc = Counter(s[:i + 1]).most_common(1)[0][1]
        if mc < 4:
            return [True] * n
    thr = math.sqrt(s[i] * s[i + 1])
    return [x > thr for x in v]


def decimate(ta, y, maxn=400):
    n = len(ta)
    if n <= maxn:
        return ta, y
    step = n / maxn
    idx = [int(i * step) for i in range(maxn)]
    return [ta[i] for i in idx], [y[i] for i in idx]


def best_split(td, yd):
    """Split index maximising |median(post)-median(pre)| on log values."""
    n = len(yd)
    best = None
    for k in range(1, n):
        pre_n = k
        post_n = n - k
        if pre_n < 3 or post_n < 4:
            continue
        if td[k - 1] - td[0] < 10.0:
            continue
        if td[-1] - td[k] < 14.0:
            continue
        d = med(yd[k:]) - med(yd[:k])
        if best is None or abs(d) > abs(best[0]):
            best = (d, k)
    return best


def find_onset(ta, y, k):
    """Onset = first clearly elevated reading. b0 starts from the earliest
    quarter of the pre-split segment (least contaminated by the change),
    then is refined once from the pre-onset readings. A candidate onset
    needs a 5-reading median clearly above baseline AND a 10-reading
    median still above it (kills isolated glitches / transients); then
    walk back over readings that are themselves clearly elevated."""
    n = len(y)
    b0 = med(y[:k]) if k > 0 else med(y[:max(10, n // 4)])
    onset = None
    for _ in range(2):
        j0 = None
        for j in range(0, n - 4):
            if med(y[j:j + 5]) > b0 + 0.20 and med(y[j:j + 10]) > b0 + 0.16:
                j0 = j
                break
        if j0 is None:
            return onset
        j = j0
        while j > 0 and med(y[max(0, j - 3):j]) > b0 + 0.25:
            j -= 1
        onset = j
        if j <= 0:
            return 0
        b0 = med(y[:j])
    return onset


def confirmed(ta, idx):
    """Confirmation: >=6 readings strictly before onset spanning >=10 days,
    >=7 at/after onset spanning >=14 days."""
    pre_n = idx
    post_n = len(ta) - idx
    if pre_n < 6 or post_n < 7:
        return False
    if ta[idx - 1] - ta[0] < 10.0:
        return False
    if ta[-1] - ta[idx] < 14.0:
        return False
    return True


def shape_label(ta, y, idx):
    b0 = med(y[:idx])
    post = y[idx:]
    n = len(post)
    if n >= 9:
        h = n // 3
        p1 = med(post[:h])
        p2 = med(post[h:2 * h])
        p3 = med(post[2 * h:])
    else:
        h = n // 2
        p1 = med(post[:h])
        p2 = p1
        p3 = med(post[h:])
    if p3 - b0 < 0.20 and max(p1, p2) - b0 > 0.30:
        return "spike_recovery"
    peak = max(p1, p2)
    if peak - b0 > 0.30 and peak - p3 > 0.20 and peak - p3 > 0.5 * (peak - b0):
        return "spike_recovery"
    if p3 - p1 > 0.25:
        return "sustained_rise"
    if p3 - b0 > 0.15:
        return "step_stable"
    return "no_change"


def find_spike(ta, y):
    """A run of >=5 elevated readings spanning >=2 days, with baseline
    before and a recovery after. Returns onset index or None."""
    b0 = med(y)
    thr = b0 + SPIKE_ELEV
    n = len(y)
    elev = [v > thr for v in y]
    i = 0
    while i < n:
        if not elev[i]:
            i += 1
            continue
        j = i
        gap = 0
        last = i
        while j + 1 < n:
            if elev[j + 1]:
                j += 1
                last = j
                gap = 0
            elif gap < 2:
                j += 1
                gap += 1
            else:
                break
        j = last + 1  # run is y[i:j]
        cnt = j - i
        span = ta[j - 1] - ta[i] if cnt else 0.0
        if cnt >= 5 and span >= 2.0 and i >= 6 and n - i >= 7:
            if med(y[i:j]) - b0 >= SPIKE_MED:
                if ta[i - 1] - ta[0] >= 10.0 and ta[-1] - ta[i] >= 14.0:
                    after = y[j:]
                    if len(after) >= 5:
                        rec = med(after[-5:])
                        if abs(rec - b0) <= 0.20 or abs(med(after) - b0) <= 0.20:
                            return i
        i = j if j > i else i + 1
    return None


def rule_c(ta, y):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings, last active time minus the midpoint between the last
    pre-departure active time and the first elevated tail time < 7 days."""
    n = len(y)
    for m in range(2, 6):
        if n - m < 6:
            continue
        tail = y[n - m:]
        pre = y[:n - m]
        b0 = med(pre)
        if med(tail) - b0 > TAIL_ELEV:
            if sum(1 for v in tail if v > b0 + SPIKE_ELEV) >= m - 1:
                mid = 0.5 * (ta[n - m - 1] + ta[n - m])
                if ta[-1] - mid < 7.0:
                    return True
    return False


def classify(t, v):
    mask = active_mask(v)
    ta = [t[i] for i in range(len(t)) if mask[i]]
    va = [v[i] for i in range(len(v)) if mask[i]]
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]

    td, yd = decimate(ta, y)
    bs = best_split(td, yd)
    if bs is not None and abs(bs[0]) >= CHANGE_LOG and bs[0] > 0:
        # map decimated split back to a full-series index near that time
        t_split = td[bs[1]]
        k = 0
        while k < len(ta) and ta[k] < t_split:
            k += 1
        idx = find_onset(ta, y, k)
        if idx is None or idx <= 0:
            idx = k if k > 0 else 1
        if confirmed(ta, idx):
            lab = shape_label(ta, y, idx)
            if lab == "no_change":
                return "no_change", None
            onset = 0.5 * (ta[idx - 1] + ta[idx])
            return lab, onset
        # unconfirmed departure: post-side failure -> rule C territory
        if len(ta) - idx < 7 or ta[-1] - ta[idx] < 14.0:
            return "insufficient_data", None
        # pre-side failure: cannot confirm a baseline; fall through

    sp = find_spike(ta, y)
    if sp is not None:
        onset = 0.5 * (ta[sp - 1] + ta[sp])
        return "spike_recovery", onset
    if rule_c(ta, y):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return 1
    name = ins[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "no_change", None
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
        onset = round(onset, 4)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
