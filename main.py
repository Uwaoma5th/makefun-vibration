"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR. Python 3.13, standard library
only, deterministic, no network.

Method (all in log10 space): split off the low inactive "floor" cluster,
drop isolated glitches, apply the insufficient-data rules A/B/C, then find
the first sustained upward departure from a robust baseline, walk it back
to where the baseline first departs, and classify its shape (rise / step /
spike / transient).
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _spread(a, c):
    """Robust scale of values a around centre c (1.4826 * MAD)."""
    return 1.4826 * median([abs(x - c) for x in a])


def rolling_median(a, w=5):
    h = w // 2
    out = []
    for i in range(len(a)):
        lo = max(0, i - h)
        hi = min(len(a), i + h + 1)
        out.append(median(a[lo:hi]))
    return out


def floor_mask(y):
    """True for readings in the low 'floor' cluster (inactive periods).

    Inactive readings sit well below the active level, separated by a gap
    in the sorted log values; the cluster below the gap is low in absolute
    terms (its median log is at most -0.70, while active baselines sit
    above that). Transition readings at the edges of inactive blocks may
    stretch the cluster, so no tightness is assumed. The largest gap whose
    lower cluster qualifies wins, so a step's gap (whose lower cluster is
    the active baseline) never masks a real floor gap.
    """
    n = len(y)
    s = sorted(y)
    best = None
    for i in range(n - 1):
        if i + 1 > int(0.80 * n):
            break
        gap = s[i + 1] - s[i]
        if gap < 0.15:
            continue
        lo = s[:i + 1]
        if len(lo) < 2 or max(lo) - min(lo) > 0.85:
            continue
        if median(lo) > -0.70:
            continue
        if best is None or gap > best[0]:
            best = (gap, i)
    if best is None:
        return [False] * n
    _, i = best
    cut = 0.5 * (s[i] + s[i + 1])
    return [v < cut for v in y]


def glitch_mask(t, y, active):
    """True for isolated single-reading outliers among active readings."""
    idx = [i for i in range(len(y)) if active[i]]
    bad = [False] * len(y)
    for k, i in enumerate(idx):
        nb = [y[j] for j in idx[max(0, k - 2):k] + idx[k + 1:k + 3]]
        if len(nb) < 2:
            continue
        m = median(nb)
        if abs(y[i] - m) > 0.5 and max(nb) - min(nb) < 0.4:
            bad[i] = True
    return bad


def classify(t, v):
    n = len(t)
    y = [math.log10(x) if x > 0 else -12.0 for x in v]
    if n == 0:
        return "insufficient_data", None
    fl = floor_mask(y)
    active = [not f for f in fl]
    at = [t[i] for i in range(n) if active[i]]
    # Rule A: fewer than 15 active readings (glitches count).
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    gl = glitch_mask(t, y, active)
    # Clean active series (glitch-free values, active timestamps).
    ct = [t[i] for i in range(n) if active[i] and not gl[i]]
    cy = [y[i] for i in range(n) if active[i] and not gl[i]]
    m = len(ct)
    if m < 13:
        return "no_change", None
    ys = rolling_median(cy)
    # Baseline: median of the first quarter, with high outliers (a restart
    # transient sitting in the window) trimmed out first. If the first few
    # readings sit well below it, the change began early and the head
    # window is the base instead.
    w = max(8, m // 4)
    b0 = median(cy[:w])
    s0 = _spread(ys[:w], b0)
    keep = [x for x in cy[:w] if x <= b0 + 2.0 * max(s0, 0.02)]
    base = median(keep) if len(keep) >= 5 else b0
    yk = [x for x in ys[:w] if x <= b0 + 2.0 * max(s0, 0.02)]
    theta = max(0.055, 3.0 * _spread(yk, base)) if len(yk) >= 3 else 0.055
    if median(cy[:6]) < base - theta:
        w = max(6, m // 10)
        base = median(cy[:w])
        theta = max(0.055, 3.0 * _spread(ys[:w], base))
    hi_thr = base + theta         # clear departure
    cont_thr = base + 0.75 * theta  # run continuation / walk-back level

    # A slow rise crosses the departure threshold late, so detect it with a
    # flat-then-linear changepoint scan (prefix sums make it O(n)) before
    # the threshold scan. The last 5 readings are excluded from the scan:
    # a rule-C tail bump (2-5 elevated readings at the very end) must not
    # be mistaken for a rise. A step's post period is flat and a spike's
    # post recovers, so neither fits a sustained rising line; the last-half
    # slope gate also rejects them.
    rise = _rise_scan(ct[:-5], ys[:-5], base, theta)
    if rise is not None:
        # Detection only: the onset comes from the local piecewise fit.
        # Anchor the departure at the first threshold crossing at or after
        # the scan's kink (an early transient or cycle peak crossing must
        # not supply the onset for a later rise).
        s = next((i for i in range(rise, m) if ys[i] > hi_thr), rise)
        return "sustained_rise", _rise_onset(ct, ys, s, base)

    # Find departures, skipping brief transients. A recovered spike-like
    # run is kept as a candidate while scanning continues: a later
    # confirmed change (a step after an early transient) overrides it.
    spike_onset = None
    j = 0
    while j < m:
        if ys[j] <= hi_thr:
            j += 1
            continue
        # Walk back to where the baseline first departs (last reading still
        # inside the baseline band).
        s = j
        while s > 0 and ys[s - 1] > cont_thr:
            s -= 1
        # Elevated run: ends after 2 consecutive readings back near base.
        e = j
        dips = 0
        while e < m:
            if ys[e] > cont_thr:
                dips = 0
            else:
                dips += 1
                if dips >= 2:
                    break
            e += 1
        run_end = e - dips + 1 if dips >= 2 else e
        run = list(range(s, run_end))
        nrun = len(run)
        span = ct[run[-1]] - ct[run[0]] if nrun else 0.0
        peak = max(ys[i] for i in run) if nrun else base
        elev = peak - base
        tail = run_end >= m  # run reaches the end of the series

        if tail:
            # Rule C: departure only at the very end. Count from the first
            # clearly elevated reading, not from the walk-back point. The
            # tail must also be clearly above the LOCAL pre-tail level (a
            # dense burst of baseline readings at a cycle peak is not one),
            # and the departure must be sudden: if many of the readings
            # just before the tail are already above the continuation level,
            # this is a gradual rise that only crossed the high threshold
            # at the end, not a tail-only departure.
            e0 = next((i for i in run if ys[i] > hi_thr), s)
            pre = ys[max(0, e0 - 10):e0]
            tail_elev = (median(ys[e0:]) - median(pre)) if len(pre) >= 3 else None
            gradual = sum(1 for x in ys[max(0, e0 - 15):e0]
                          if x > cont_thr) >= 5
            if (2 <= m - e0 <= 5 and tail_elev is not None
                    and tail_elev >= theta and not gradual
                    and _rule_c_time(at, ct, e0)):
                return "insufficient_data", None
            if nrun < 3 or span < 1.0 or elev < theta:
                j = max(run_end, j + 1)
                continue
            # A later confirmed change overrides an earlier spike candidate.
            if nrun < 7 or span < 14.0:
                if spike_onset is not None:
                    return "spike_recovery", spike_onset
                j = max(run_end, j + 1)
                continue
            late = median([cy[i] for i in run[int(0.75 * nrun):]]) if nrun >= 4 else peak
            if _matches_earlier(cy, s, late, elev):
                return "no_change", None
            if _is_rise(ct, ys, s, base, peak):
                return "sustained_rise", _rise_onset(ct, ys, s, base)
            return "step_stable", _split_onset(ct, cy, s, run_end)

        # Recovered run: spike if multi-reading, multi-day, sustained peak.
        if nrun >= 4 and span >= 1.5 and elev >= theta:
            hot = [i for i in run if ys[i] > base + 0.7 * elev]
            hspan = ct[hot[-1]] - ct[hot[0]] if len(hot) >= 3 else 0.0
            if len(hot) >= 3 and hspan >= 1.5:
                spike_onset = _split_onset(ct, cy, s, run_end)
        # Too brief to be a spike: a transient; keep scanning.
        j = max(run_end, j + 1)

    if spike_onset is not None:
        return "spike_recovery", spike_onset
    return "no_change", None


def _rise_scan(ct, ys, base, theta):
    """Flat-then-linear changepoint scan. Returns the kink index if a
    sustained rise fits clearly better than a flat line, else None."""
    m = len(ct)
    if m < 20:
        return None
    # Prefix sums.
    sy = [0.0] * (m + 1)
    syy = [0.0] * (m + 1)
    st = [0.0] * (m + 1)
    stt = [0.0] * (m + 1)
    sty = [0.0] * (m + 1)
    for i in range(m):
        y = ys[i]
        t = ct[i]
        sy[i + 1] = sy[i] + y
        syy[i + 1] = syy[i] + y * y
        st[i + 1] = st[i] + t
        stt[i + 1] = stt[i] + t * t
        sty[i + 1] = sty[i] + t * y
    sse0 = syy[m] - sy[m] * sy[m] / m
    if sse0 <= 0:
        return None
    best = None
    for k in range(6, m - 6):
        if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
            continue
        n1 = k
        sse_pre = syy[k] - sy[k] * sy[k] / n1
        n2 = m - k
        sy2 = sy[m] - sy[k]
        st2 = st[m] - st[k]
        stt2 = stt[m] - stt[k]
        sty2 = sty[m] - sty[k]
        syy2 = syy[m] - syy[k]
        den = n2 * stt2 - st2 * st2
        if den <= 0:
            continue
        slope = (n2 * sty2 - st2 * sy2) / den
        if slope <= 0:
            continue
        inter = (sy2 - slope * st2) / n2
        sse_post = syy2 - inter * sy2 - slope * sty2
        sse = sse_pre + sse_post
        if best is None or sse < best[0]:
            best = (sse, k, slope)
    if best is None:
        return None
    sse, k, slope = best
    amp = slope * (ct[-1] - ct[k])
    if amp < max(0.15, 2.0 * theta):
        return None
    if sse > 0.75 * sse0:
        return None
    peak = max(ys[k:])
    if not _is_rise(ct, ys, k, base, peak):
        return None
    return k


def _rule_c_time(at, ct, e0):
    """Rule C time condition on full active timestamps (glitches kept)."""
    k = 0
    while k < len(at) and at[k] < ct[e0]:
        k += 1
    pre_t = at[k - 1] if k > 0 else at[0]
    return at[-1] - 0.5 * (pre_t + ct[e0]) < 7.0


def _ls_slope(pts):
    """Least-squares slope of (x, y) points."""
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _is_rise(ct, ys, s, base, peak):
    """Rise if the level keeps climbing through the last half of the post
    period (a step's plateau is flat there)."""
    post_t = ct[s:]
    post_y = ys[s:]
    if len(post_y) < 8:
        return False
    t0, t1 = post_t[0], post_t[-1]
    if t1 - t0 < 7.0:
        return False
    mid = t0 + 0.5 * (t1 - t0)
    late = [(post_t[i], post_y[i]) for i in range(len(post_t))
            if post_t[i] >= mid]
    if len(late) < 4:
        return False
    pts = []
    for b in range(5):
        lo = mid + b * (t1 - mid) / 5.0
        hi = mid + (b + 1) * (t1 - mid) / 5.0
        w = [y for (tt, y) in late if lo <= tt < hi or (b == 4 and tt == t1)]
        if w:
            pts.append((0.5 * (lo + hi), median(w)))
    if len(pts) < 3:
        return False
    slope = _ls_slope(pts)
    return slope > 0 and slope * (t1 - mid) > max(0.04, 0.2 * (peak - base))


def _split_onset(ct, cy, s, run_end):
    """Best split point (by MAD loss) near the departure; onset is the
    midpoint between the readings either side of the split. The search is
    confined to a small window around the departure: for a long plateau
    the split is at its start, and searching the whole run is O(n^2)."""
    a = max(0, s - 12)
    b = min(len(ct), run_end + 3, s + 20)
    best = None
    for k in range(a + 3, b - 2):
        pre = cy[a:k]
        post = cy[k:b]
        if len(pre) < 3 or len(post) < 3:
            continue
        mp = median(pre)
        mq = median(post)
        loss = sum(abs(x - mp) for x in pre) + sum(abs(x - mq) for x in post)
        if best is None or loss < best[0]:
            best = (loss, k)
    if best is None:
        return 0.5 * (ct[s - 1] + ct[s]) if s > 0 else ct[0]
    k = best[1]
    return 0.5 * (ct[k - 1] + ct[k])


def _rise_onset(ct, ys, s, base):
    """Fit flat-then-linear (rising) to the post-departure series; the
    kink time is the onset. Grid-searches the kink over candidate indices
    near the detected departure."""
    m = len(ct)
    a = max(0, s - 10)
    best = None
    for k in range(max(a + 5, s - 8), min(m - 7, s + 13)):
        pre = ys[a:k]
        post = ys[k:k + 80]
        if len(pre) < 5 or len(post) < 7:
            continue
        b = median(pre)
        slope = _ls_slope(list(zip(ct[k:k + len(post)], post)))
        if slope < 0:
            continue
        sse = sum((x - b) ** 2 for x in pre)
        sse += sum((post[i] - (b + slope * (ct[k + i] - ct[k]))) ** 2
                   for i in range(len(post)))
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return 0.5 * (ct[s - 1] + ct[s]) if s > 0 else ct[0]
    return ct[best[1]]


def _matches_earlier(cy, s, late, elev):
    """True if an earlier sustained window already sat at the late level.

    A genuine earlier regime has most of its readings near that level; a
    window that merely contains a brief transient does not count.
    """
    tol = max(0.05, 0.3 * elev)
    for a in range(0, max(0, s - 6)):
        w = cy[a:a + 7]
        if len(w) < 7:
            continue
        if abs(median(w) - late) > tol:
            continue
        if sum(1 for x in w if abs(x - late) <= tol) >= 5:
            return True
    return False


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            d = json.load(f)
        label, onset = classify(d["timestamps"], d["values"])
        if label not in ("no_change", "insufficient_data"):
            onset = round(float(onset), 4)
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
