#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (resubmit v3).

Stdlib only. Pipeline: split inactive floor readings from active ones
(largest multiplicative gap + time-overlap test, so a dense floor band
and a genuine step are told apart); drop isolated glitches (a reading
is only a glitch when it towers over BOTH immediate neighbours, so a
genuine 2-3 reading spike is never touched); find the best sustained
upward split under the brief's confirmation constraints (sharp local
jump first, global median split for gradual rises; a jump only counts
when the level shift persists); refine onset anchored at the split,
with a regression extrapolation for gradual rises; classify the
post-onset shape (spike / still-climbing rise / plateau step); else
spike scan, rule C, no_change.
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
    cluster sits inside the active span, or the floor dominates the
    whole series with the active readings confined to a short block).
    A low block at the very start or end is also a floor when the gap
    is large and the block is a small minority. A side with a single
    reading only counts for a very large gap (>=10x), so one glitch
    can never fake a floor; a lone active reading above a dominant
    floor still counts, so rule A/B cases are caught."""
    n = len(v)
    if n < 4:
        return [True] * n
    order = sorted(range(n), key=lambda i: v[i])
    s = [v[i] for i in order]
    total = t[-1] - t[0]
    cands = []
    for i in range(1, n - 1):
        if i + 1 < 1 or n - 1 - i < 1:
            continue
        r = s[i + 1] / s[i] if s[i] > 0 else 0.0
        if r >= 1.5:
            cands.append((r, i))
    cands.sort(reverse=True)
    for r, i in cands:
        if (i + 1 < 2 or n - 1 - i < 2) and r < 10.0:
            continue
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
        # a dominant floor confines the active readings to a short block
        # (under 14 days: any longer and it could be a confirmed change,
        # so a late step is never masked as a floor).
        dominant = (hi1 - hi0 < 14.0 and lo1 - lo0 >= 0.7 * total
                    and r >= 2.0)
        if (r >= 2.5 and overlap) or (r >= 1.5 and strong_overlap) \
                or dominant or (r >= 2.5 and len(low) < 0.3 * n
                                and disjoint_edge):
            thr = math.sqrt(s[i] * s[i + 1])
            return [x > thr for x in v]
    return [True] * n


def deglitch(y):
    """Replace a reading far above BOTH neighbouring medians (an isolated
    glitch) by the local median -- but only when it also towers over
    BOTH immediate neighbours. A genuine multi-reading elevation has
    an elevated neighbour, so spikes, step edges and rises are safe."""
    n = len(y)
    out = list(y)
    for i in range(n):
        lo = y[max(0, i - 3):i]
        hi = y[i + 1:i + 4]
        if lo and hi and y[i] - med(lo) > 0.6 and y[i] - med(hi) > 0.6:
            if i > 0 and i < n - 1 and y[i] - y[i - 1] > 0.5 \
                    and y[i] - y[i + 1] > 0.5:
                out[i] = 0.5 * (med(lo) + med(hi))
    return out


def best_split(ta, y):
    """Split for the change. First a sharp local jump: the median of the
    10 readings after a split minus the 10 before it. A jump only counts
    when the level shift persists over the whole series (the median of
    everything after minus everything before is a fair share of the
    local jump), so a transient or a spike cannot fake one. If no sharp
    jump exists, fall back to the split maximising median(post) -
    median(pre) over the whole series, which catches gradual rises.
    Decimated for speed."""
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
        if d <= 0:
            continue
        g = med(yd[k:]) - med(yd[:k])
        if g < 0.12 or g < 0.4 * d:
            continue
        if jump is None or d > jump[0]:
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


def find_onset(ta, y, k, lo_min=0, d=1.0):
    """First sustained elevation near the split: the median of the
    readings in a 5-day window clearly above baseline, with the median
    of the next 14 days still above it (kills brief transients and
    lone glitches). The trigger window is TIME-based, not count-based:
    a 5-reading window on a sparse series can span 20+ days and the
    old span cap rejected every candidate, so the trigger never fired
    at all and the onset fell back to the (much later) split time.
    Anchored within 60 days before the split, so early transients
    cannot hijack the onset. The baseline starts as the median of the
    pre-split segment and is re-estimated from the pre-onset segment
    over three passes. Walk back over readings that are themselves
    clearly elevated (up to 12 days before the trigger), so a ramp is
    walked back to its start. Thresholds scale with the split size d,
    so small steps (which barely clear the split gate) are not held
    to the same elevation bar as large ones."""
    trig = min(0.20, 0.5 * d)
    pers = min(0.16, 0.4 * d)
    walk = min(0.25, 0.6 * d)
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
            w5 = [y[q] for q in range(j, n) if ta[q] <= ta[j] + 5.0]
            if len(w5) < 3 or med(w5) <= b0 + trig:
                continue
            w = [y[q] for q in range(j, n) if ta[q] <= ta[j] + 14.0]
            if len(w) < 5 or med(w) <= b0 + pers:
                continue
            j0 = j
            break
        if j0 is None:
            return idx
        j = j0
        while (j > lo and ta[j] > ta[j0] - 12.0
               and med(y[max(lo, j - 3):j]) > b0 + walk):
            j -= 1
        # Walk forward to where the elevation actually starts: the
        # trigger window's median can be lifted by readings near its
        # far end, which would report the onset days before the change.
        # The onset is the first reading whose 3-reading median is
        # already elevated (a single noisy reading cannot lift a median).
        # Bounded to 5 days past the trigger -- the window itself is
        # 5 days, so a trigger fired early by it cannot be more than
        # that far ahead of the change.
        while (j + 1 < n and ta[j + 1] <= ta[j0] + 5.0
               and med(y[j:min(n, j + 3)]) <= b0 + trig):
            j += 1
        idx = j
        if j <= lo:
            return idx if idx > 0 else 0
        b0 = med(y[:j])
    return idx


def regress_onset(ta, y, idx, b0):
    """Refine a trigger onset for a GRADUAL rise. The trigger fires
    when the 5-reading median clears the baseline, which for a slow
    rise is many days after the true onset, so extrapolate the early
    post-trigger trend back to the baseline -- but only when the change
    is gradual (a gentle local slope at the trigger and a gentle
    fitted slope; a sharp step or a steep ramp needs no extrapolation
    and its trigger is already right). The local test is a SLOPE, not
    an absolute jump: a sampling gap can hide a slow rise for two
    weeks, so the readings across the gap jump a lot even though the
    rise itself is gentle. Guarded so it cannot run away into an
    earlier transient or a drifting baseline: the readings between
    the estimate and the trigger must already sit above the baseline,
    and the readings just before the estimate must not. The fit window
    gathers at least 5 readings (up to 25 days) so a sparse series
    still yields a fit. Returns a refined index, or None."""
    n = len(y)
    if idx <= 0 or idx >= n - 4:
        return None
    t0 = ta[idx]
    pre = med(y[max(0, idx - 5):idx])
    post = med(y[idx:idx + 5])
    pre_t = med(ta[max(0, idx - 5):idx])
    post_t = med(ta[idx:idx + 5])
    if post_t > pre_t and (post - pre) / (post_t - pre_t) >= 0.05:
        return None
    xs = []
    ys = []
    for q in range(idx, n):
        if ta[q] - t0 > 25.0:
            break
        xs.append(ta[q])
        ys.append(y[q])
        if len(xs) >= 5 and ta[q] - t0 > 12.0:
            break
    t_reg = None
    if len(xs) >= 5:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 0:
            sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
            slope = sxy / sxx
            if 0.004 <= slope < 0.05:
                t_reg = mx + (b0 - my) / slope
                if t_reg > t0 or t_reg < t0 - 40.0:
                    t_reg = None
        # A rise that ACCELERATES (gentle at first, steeper later) is
        # under-extrapolated by a straight line: the fit sees the
        # steep late phase and puts the onset too late. A quadratic
        # fit captures the curvature; its earlier root (if it lands
        # before the linear estimate and inside the window) is the
        # better onset. Only used when the curvature is positive and
        # the root is sane, so a plain linear rise is untouched.
        if len(xs) >= 6:
            u = [x - mx for x in xs]
            w = [yy - my for yy in ys]
            suu = sum(a * a for a in u)
            suuu = sum(a ** 3 for a in u)
            suuuu = sum(a ** 4 for a in u)
            suw = sum(a * b for a, b in zip(u, w))
            suuw = sum(a * a * b for a, b in zip(u, w))
            det = suuuu * suu - suuu * suuu
            if det > 0:
                c2 = (suuw * suu - suuu * suw) / det
                b1 = (suw * suuuu - suuu * suuw) / det
                if c2 > 0.0002 and 0.004 <= b1 < 0.05:
                    # solve c2*z^2 + b1*z + (my - b0) = 0, z = t - mx.
                    # Both roots are negative; take the one nearer the
                    # fit window (the first crossing going back). The
                    # farther root is the parabola curving back up on
                    # the far side of its vertex -- unphysical.
                    disc = b1 * b1 - 4 * c2 * (my - b0)
                    if disc >= 0:
                        sq = math.sqrt(disc)
                        z = (-b1 + sq) / (2 * c2)
                        t_q = mx + z
                        if t0 - 40.0 <= t_q < t0 and (t_reg is None or t_q < t_reg):
                            t_reg = t_q
    if t_reg is None:
        return None
    mid = [y[q] for q in range(n) if t_reg <= ta[q] < t0]
    if mid and med(mid) <= b0 + 0.05:
        return None
    pre = [y[q] for q in range(n) if t_reg - 10.0 <= ta[q] < t_reg]
    if pre and med(pre) > b0 + 0.10:
        return None
    r = idx
    while r > 0 and ta[r - 1] >= t_reg:
        r -= 1
    return r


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
    earlier part peaked. Rise: the level in the first week after onset
    is still clearly below the late level (still climbing), or the
    tertile medians keep climbing across the post segment. Else a
    plateau."""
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
    if p3 - p1 > 0.25:
        return "sustained_rise"
    return "step_stable"


def find_spike(ta, y):
    """A run of >=2 elevated readings spanning >=1 day, median
    elevation >=0.35 log, with >=6 readings spanning >=10 days before
    it, >=7 spanning >=14 days after its start, and a recovery to
    baseline. Two readings is enough: a genuine spike is multi-reading
    by the brief, and lone glitches are already removed by deglitch,
    so a surviving pair is a real elevation, not noise. The span bar
    is 1 day, not 2: on a sparse series two readings of a genuine
    3-day spike can sit 1.6 days apart. A run is rejected when the
    readings just before it are already elevated -- a real spike is
    the FIRST departure from baseline, while a wide floor band (whose
    own spread tops the elevation bar) leaves elevated readings
    everywhere, including right before any candidate run."""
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
        if (len(ev) >= 2 and ta[ev[-1]] - ta[ev[0]] >= 1.0
                and med([y[k] for k in ev]) - b0 >= 0.35
                and i >= 6 and ta[i - 1] - ta[0] >= 10.0
                and len(ta) - i >= 7 and ta[-1] - ta[i] >= 14.0):
            before = [y[q] for q in range(max(0, i - 1), -1, -1)
                      if ta[i] - ta[q] <= 10.0]
            if sum(1 for q in before if q > thr) >= 2:
                i = last + 1 if last >= i else i + 1
                continue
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


def sustained(td, yd, idx, d=1.0):
    """A change is sustained when most post-onset readings are clearly
    elevated (>=5 of them, >=55% of the post segment, spanning >=7 days).
    The elevation bar scales with the split size, so a small step is
    not held to the large-change bar. A rule-C tail (2-5 elevated
    readings at the very end) or recurring operating levels (~50%
    elevated) fail this."""
    thr = min(0.20, 0.5 * d)
    b0 = med(yd[:idx])
    ev = [i for i in range(idx, len(td)) if yd[i] > b0 + thr]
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
        idx = find_onset(td, yd, k, d=bs[0])
        if idx is None or idx <= 0:
            idx = k if k > 0 else 1
        b0 = med(yd[:idx]) if idx > 0 else med(yd[:10])
        ridx = regress_onset(td, yd, idx, b0)
        if ridx is not None and confirmed(td, ridx):
            idx = ridx
        if confirmed(td, idx):
            lab = shape_label(td, yd, idx)
            if lab == "spike_recovery":
                return lab, 0.5 * (td[idx - 1] + td[idx])
            if lab == "no_change":
                return "no_change", None
            if sustained(td, yd, idx, bs[0]):
                return lab, 0.5 * (td[idx - 1] + td[idx])
        elif idx > 0 and (idx < 6 or td[idx - 1] - td[0] < 10.0):
            idx2 = find_onset(td, yd, k, lo_min=idx + 3, d=bs[0])
            if idx2 is not None and confirmed(td, idx2):
                lab = shape_label(td, yd, idx2)
                if lab == "spike_recovery":
                    return lab, 0.5 * (td[idx2 - 1] + td[idx2])
                if lab != "no_change" and sustained(td, yd, idx2, bs[0]):
                    return lab, 0.5 * (td[idx2 - 1] + td[idx2])
        elif len(td) - idx < 7 or td[-1] - td[idx] < 14.0:
            # only a clearly elevated tail counts as an unconfirmed
            # change; a weak noise split near the end is no_change.
            if idx > 0 and med(yd[idx:]) - med(yd[:idx]) > 0.30:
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
