"""Delay-aware joint calibration (C_single) with one threshold per active detector."""
import numpy as np

MAX_FP = 3  # 12 calibration runs per system, alpha = 0.25


def smooth(x, width):
    if width == 1:
        return x
    start = np.flatnonzero(np.isfinite(x))[0]
    values = x[start:]
    if not np.all(np.isfinite(values)):
        raise ValueError("Expected contiguous predictions after warm-up")
    sums = np.r_[0., np.cumsum(values, dtype=float)]
    end = np.arange(1, len(sums))
    left = np.maximum(0, end - width)
    return np.r_[x[:start], (sums[end] - sums[left]) / (end - left)]


def crossings(t, x, threshold):
    above = x > threshold
    return t[above & ~np.r_[False, above[:-1]]]


def profiles(rows, index, joint):
    pairs = [(r[0], r[index]) for r in rows]
    finite = np.concatenate([x[np.isfinite(x)] for _, x in pairs])
    grid = set(np.quantile(finite, np.linspace(0, 1, 201)).tolist())
    grid.add(float('inf'))
    if joint:
        healthy = np.concatenate([x[(t < 0) & np.isfinite(x)] for t, x in pairs])
        grid.add(float(np.quantile(healthy, .999)))
    for threshold in sorted(grid):
        false_runs, first = set(), []
        for i, (t, x) in enumerate(pairs):
            times = crossings(t, x, threshold)
            if np.any(times < 0):
                false_runs.add(i)
            hits = times[times >= 0]
            first.append(int(hits[0]) if len(hits) else np.inf)
        if len(false_runs) <= MAX_FP:
            yield threshold, false_runs, first


def screen(predict_epoch):
    cache = {}

    def evaluate(epoch, width):
        if epoch not in cache:
            cache[epoch] = predict_epoch(epoch)
        rows = [(t, h, smooth(l, width)) for t, h, l in cache[epoch]]
        if len(rows) != 12:
            raise ValueError("Expected 12 calibration runs")
        p, neg_f, _ = max((sum(d < np.inf for d in first), -len(fp), v)
                          for v, fp, first in profiles(rows, 2, False))
        return (p, neg_f, -width, epoch), rows

    best = evaluate(8, 1)
    if best[0][0] < 9:
        for epoch in (2, 4, 6, 8):
            for width in (1, 30, 60, 90):
                if (epoch, width) != (8, 1):
                    candidate = evaluate(epoch, width)
                    if candidate[0] > best[0]:
                        best = candidate
    return best[0][3], -best[0][2], best[1]


def calibrate(rows):
    if len(rows) != 12:
        raise ValueError("Expected 12 calibration runs")
    best = None
    temporal = list(profiles(rows, 2, True))
    for u, f1, d1 in profiles(rows, 1, True):
        for v, f2, d2 in temporal:
            fp = len(f1 | f2)
            if fp > MAX_FP:
                continue
            hits = [d for d in map(min, d1, d2) if d < np.inf]
            active = [x if x < np.inf else None for x in (u, v)]
            rank = (len(hits), -fp, -sum(hits), -sum(x is not None for x in active),
                    *(x if x is not None else -np.inf for x in active))
            if best is None or rank > best:
                best = rank
                config = dict(residual=active[0], lstm=active[1],
                              calTP=len(hits), calFP=fp)
    return config


def replay(t, h, l, config):
    def alerts(x, threshold):
        if threshold is None:
            return []
        return [int(a) for a in crossings(t, x, threshold) if -300 <= a < 300]

    history = alerts(h, config['residual'])
    lstm = alerts(l, config['lstm'])
    return dict(history=history, lstm=lstm, fusion=sorted(set(history + lstm)))
