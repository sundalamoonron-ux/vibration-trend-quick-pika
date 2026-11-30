#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (resubmit v2).

Pipeline (stdlib only): split inactive floor readings from active ones
(largest multiplicative gap + time-overlap test, so a dense floor band
and a genuine step are told apart); drop isolated glitches; find the
best sustained upward split under the brief's confirmation constraints
(sharp local jump first, global median split for gradual rises); refine
onset anchored at the split; classify the post-onset shape (spike /
still-climbing rise / plateau step); else spike scan, rule C,
no_change.
"""
import json
import math
import os
import sys


def med(a):
    s = sorted(a)
    n = len(s)
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def floor_active(t, v):
    """True for active readings. A floor is a low band below a large
    multiplicative gap. A genuine step is told apart by TIME: a step's
    low side ends where its high side begins (disjoint time ranges),
    while a floor's readings share time with the active ones (a floor
    cluster sits inside the active span, or the floor dominates the whole
    series with the active readings confined to a short block, rule B).
    A low block at the very start or end is also a floor when the gap is
    large and the block is a small minority."""
    n = len(v)
    if n < 4:
        return [True] * n
    order = sorted(range(n), key=lambda i: v[i])
    s = [v[i] for i in order]
    total = t[-1] - t[0]
    cands = []
    for i in range(1, n - 1):
        if i + 1 < 2 or n - 1 - i < 2:
            continue
        r = s[i + 1] / s[i] if s[i] > 0 else 0.0
        if r >= 1.5:
            cands.append((r, i))
    cands.sort(reverse=True)
    for r, i in cands:
        low = order[:i + 1]
        hi = order[i + 1:]
        ls = sorted(v[j] for j in low)
        bim = any(ls[k + 1] / ls[k] >= 2.0
                  for k in range(4, len(ls) - 5))
        if bim:
            continue
        low_t = [t[j] for j in low]
        high_t = [t[j] for j in hi]
        lo0, lo1 = min(low_t), max(low_t)
        hi0, hi1 = min(high_t), max(high_t)
        inter = max(0.0, min(lo1, hi1) - max(lo0, hi0))
        shorter = min(lo1 - lo0, hi1 - hi0)
        overlap = shorter > 0 and inter >= 0.3 * shorter
        strong_overlap = shorter > 0 and inter >= 0.8 * shorter
        disjoint_edge = lo1 <= hi0 or hi1 <= lo0
        dominant = (hi1 - hi0 <= 0.4 * total and lo1 - lo0 >= 0.7 * total
                    and r >= 2.0)
        if (r >= 2.5 and overlap) or (r >= 1.5 and strong_overlap) \
                or dominant or (r >= 2.5 and len(low) < 0.3 * n
                                and disjoint_edge):
            thr = math.sqrt(s[i] * s[i + 1])
            return [x > thr for x in v]
    return [True] * n


def deglitch(y):
    """Replace a reading far above BOTH neighbouring medians (an isolated
    glitch) by the local median. Real transitions are safe: one side of a
    genuine onset is elevated, so the both-sides test fails."""
    n = len(y)
    out = list(y)
    for i in range(n):
        lo = y[max(0, i - 3):i]
        hi = y[i + 1:i + 4]
        if lo and hi and y[i] - med(lo) > 0.6 and y[i] - med(hi) > 0.6:
            out[i] = 0.5 * (med(lo) + med(hi))
    return out


def best_split(ta, y):
    """Split for the change. First a sharp local jump: the median of the 10
    readings after a split minus the 10 before it. A drifting baseline
    cannot fake one (its local difference is small), while a step or spike
    start shows up clearly. If no sharp jump exists, fall back to the
    split maximising median(post)-median(pre) over the whole series, which
    catches gradual rises. Decimated for speed."""
    n = len(ta)
    if n > 300:
        step = n / 300.0
        idx = [int(k * step) for k in range(300)]
        td = [ta[k] for k in idx]
        yd = [y[k] for k in idx]
    else:
        td, yd = ta, y
    m = len(td)
    jump = None
    for k in range(2, m - 2, 2):
        if k < 6 or m - k < 7:
            continue
        if td[k - 1] - td[0] < 10.0 or td[-1] - td[k] < 14.0:
            continue
        d = med(yd[k:k + 10]) - med(yd[max(0, k - 10):k])
        if d > 0 and (jump is None or d > jump[0]):
            jump = (d, td[k])
    if jump is not None and jump[0] >= 0.5:
        return jump
    best = None
    for k in range(2, m - 2, 2):
        if k < 4 or m - k < 5:
            continue
        if td[k - 1] - td[0] < 10.0 or td[-1] - td[k] < 14.0:
            continue
        d = med(yd[k:]) - med(yd[:k])
        if d > 0 and (best is None or d > best[0]):
            best = (d, td[k])
    return best


def find_onset(ta, y, k, lo_min=0):
    """First sustained elevation near the split: a 5-reading median clearly
    above baseline with the median of the next 14 days still above it
    (kills brief transients and lone glitches, and works on sparse series
    where 10 readings span too much time). Windows are index-based but
    must span <=10 days, so sparse sampling cannot smear a later change
    into an early window. Anchored within 60 days before the split, so
    early transients cannot hijack the onset. The baseline starts as the
    median of the pre-split segment and is re-estimated from the pre-onset
    segment over three passes, which converges onto the true onset for
    slow rises. Walk back over readings that are themselves clearly
    elevated (baseline+0.25), up to 12 days before the trigger, so a ramp
    is walked back to its start while a slowly drifting baseline is not."""
    n = len(y)
    t0 = ta[k] if k < n else ta[-1]
    lo = 0
    while lo < k and ta[lo] < t0 - 60.0:
        lo += 1
    lo = max(lo, lo_min)
    b0 = med(y[:k]) if k > 0 else med(y[:10])
    idx = None
    for _ in range(3):
        j0 = None
        for j in range(lo, min(k + 1, n - 4)):
            if ta[j + 4] - ta[j] > 10.0:
                continue
            if med(y[j:j + 5]) <= b0 + 0.20:
                continue
            w = [y[q] for q in range(j, n) if ta[q] <= ta[j] + 14.0]
            if len(w) < 5 or med(w) <= b0 + 0.16:
                continue
            j0 = j
            break
        if j0 is None:
            return idx
        j = j0
        while (j > lo and ta[j] > ta[j0] - 12.0
               and med(y[max(lo, j - 3):j]) > b0 + 0.25):
            j -= 1
        idx = j
        if j <= lo:
            return idx if idx > 0 else 0
        b0 = med(y[:j])
    return idx


def confirmed(ta, idx):
    """Brief's confirmation: >=6 readings strictly before onset spanning
    >=10 days, >=7 at/after onset spanning >=14 days."""
    if idx < 6 or len(ta) - idx < 7:
        return False
    if ta[idx - 1] - ta[0] < 10.0 or ta[-1] - ta[idx] < 14.0:
        return False
    return True


def shape_label(ta, y, idx):
    """Post-onset shape. Spike: late level back near baseline while an
    earlier part peaked. Rise: the level in the first week after onset is
    still clearly below the late level (still climbing). Else a plateau."""
    b0 = med(y[:idx])
    post = y[idx:]
    n = len(post)
    t0 = ta[idx]
    ew = [post[i] for i in range(n) if 3.0 <= ta[idx + i] - t0 <= 10.0]
    late = post[(3 * n) // 4:]
    if len(late) < 3:
        late = post[-3:]
    h = n // 3
    p1 = med(post[:h]) if h else med(post)
    p2 = med(post[h:2 * h]) if h else p1
    p3 = med(post[2 * h:]) if h else med(post)
    if p3 - b0 < 0.20 and max(p1, p2) - b0 > 0.30:
        return "spike_recovery"
    peak = max(p1, p2)
    if peak - b0 > 0.30 and peak - p3 > 0.20 and peak - p3 > 0.5 * (peak - b0):
        return "spike_recovery"
    if len(ew) >= 3 and med(late) - med(ew) > 0.30:
        return "sustained_rise"
    if len(ew) < 3 and p3 - p1 > 0.25:
        return "sustained_rise"
    return "step_stable"


def find_spike(ta, y):
    """A run of >=3 elevated readings spanning >=2 days, median elevation
    >=0.35 log, with >=6 readings spanning >=10 days before it, >=7
    spanning >=14 days after its start, and a recovery to baseline."""
    b0 = med(y)
    thr = b0 + 0.25
    n = len(y)
    elev = [v > thr for v in y]
    i = 0
    while i < n:
        if not elev[i]:
            i += 1
            continue
        j = i
        last = i
        gap = 0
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
        ev = [k for k in range(i, last + 1) if elev[k]]
        if (len(ev) >= 3 and ta[ev[-1]] - ta[ev[0]] >= 2.0
                and med([y[k] for k in ev]) - b0 >= 0.35
                and i >= 6 and ta[i - 1] - ta[0] >= 10.0
                and len(ta) - i >= 7 and ta[-1] - ta[i] >= 14.0):
            after = y[last + 1:]
            if len(after) >= 3 and abs(med(after[-5:]) - b0) <= 0.20:
                return i
        i = last + 1 if last >= i else i + 1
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
        if med(tail) - b0 > 0.35:
            if sum(1 for v in tail if v > b0 + 0.25) >= m - 1:
                mid = 0.5 * (ta[n - m - 1] + ta[n - m])
                if ta[-1] - mid < 7.0:
                    return True
    return False


def sustained(td, yd, idx):
    """A change is sustained when most post-onset readings are clearly
    elevated (>=5 of them, >=55% of the post segment, spanning >=7 days).
    A rule-C tail (2-5 elevated readings at the very end) or recurring
    operating levels (~50% elevated) fail this."""
    b0 = med(yd[:idx])
    ev = [i for i in range(idx, len(td)) if yd[i] > b0 + 0.20]
    return (len(ev) >= 5 and len(ev) >= 0.55 * (len(td) - idx)
            and td[ev[-1]] - td[ev[0]] >= 7.0)


def classify(t, v):
    mask = floor_active(t, v)
    ta = [t[i] for i in range(len(t)) if mask[i]]
    va = [v[i] for i in range(len(v)) if mask[i]]
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = deglitch([math.log(x) for x in va])
    td, yd = ta, y
    if len(ta) > 600:
        stp = len(ta) / 600.0
        ix = [int(k * stp) for k in range(600)]
        td = [ta[i] for i in ix]
        yd = [y[i] for i in ix]
    bs = best_split(td, yd)
    if bs is not None and bs[0] >= 0.17:
        t_split = bs[1]
        k = 0
        while k < len(td) and td[k] < t_split:
            k += 1
        idx = find_onset(td, yd, k)
        if idx is None or idx <= 0:
            idx = k if k > 0 else 1
        if confirmed(td, idx):
            lab = shape_label(td, yd, idx)
            if lab == "spike_recovery":
                return lab, 0.5 * (td[idx - 1] + td[idx])
            if lab == "no_change":
                return "no_change", None
            if sustained(td, yd, idx):
                return lab, 0.5 * (td[idx - 1] + td[idx])
        elif idx > 0 and (idx < 6 or td[idx - 1] - td[0] < 10.0):
            idx2 = find_onset(td, yd, k, lo_min=idx + 3)
            if idx2 is not None and confirmed(td, idx2):
                lab = shape_label(td, yd, idx2)
                if lab == "spike_recovery":
                    return lab, 0.5 * (td[idx2 - 1] + td[idx2])
                if lab != "no_change" and sustained(td, yd, idx2):
                    return lab, 0.5 * (td[idx2 - 1] + td[idx2])
        elif len(td) - idx < 7 or td[-1] - td[idx] < 14.0:
            return "insufficient_data", None
    sp = find_spike(td, yd)
    if sp is not None:
        return "spike_recovery", 0.5 * (td[sp - 1] + td[sp])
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
