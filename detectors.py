"""DAJC detectors for 1 Hz RE2 metrics. Time is relative to injection for evaluation only."""
from pathlib import Path
import duckdb
import numpy as np
import torch
from torch import nn

TARGETS = ('cpu','mem','diskio','socket','error','latency-50','latency-90')
OFFSETS = torch.arange(-35, 1, 5)


def features(load, knot):
    average = np.full_like(load, np.nan)
    average[29:] = np.convolve(load, np.ones(30) / 30, mode='valid')
    return np.column_stack([np.ones_like(load), load, np.maximum(load - knot, 0), average])


def read(case, healthy=False):
    folder = case['id'].split('_', 1)[0]
    path = Path(case['root']) / folder / (case['id'] + '.parquet')
    query = 'SELECT * FROM read_parquet(?) ORDER BY time'
    data = duckdb.sql(query, params=[str(path)]).fetchnumpy()
    times = data.pop('time') - case['injection']
    assert np.all(np.diff(times) == 1)
    idx = times < 0 if healthy else slice(None)
    values = {k: np.ma.asarray(v[idx], dtype=float).filled(np.nan) for k, v in data.items() if k.rsplit('_', 1)[-1] in (*TARGETS, 'workload')}
    return (times[idx], values)


def fit(cases, coverage=False):
    history = [read(c, True)[1] for c in cases]
    keys = (set.union if coverage else set.intersection)(*(set(data) for data in history))
    models = {}
    for load in sorted((k for k in keys if k.endswith('_workload'))):
        available = [d for d in history if load in d]
        knot = np.nanmedian(np.concatenate([d[load] for d in available]))
        design_blocks = [features(d[load], knot) for d in available]
        service = load.removesuffix('_workload')
        for kind in TARGETS:
            key = service + '_' + kind
            if key not in keys:
                continue
            pairs = [(block, d[key]) for block, d in zip(design_blocks, available) if key in d]
            if not pairs or (coverage and sum(((np.isfinite(block).all(axis=1) & np.isfinite(v)).sum() >= 60 for block, v in pairs)) < 4):
                continue
            x = np.vstack([block for block, _ in pairs])
            y = np.concatenate([v for _, v in pairs])
            good = np.isfinite(x).all(axis=1) & np.isfinite(y)
            obs, design = (y[good], x[good])
            if len(obs) < 60 or (not coverage and np.std(obs) < 1e-08):
                continue
            center = np.median(obs)
            coef = np.linalg.lstsq(design, obs, rcond=None)[0]
            scales = [max(np.quantile(abs(obs - p), 0.95), 0.01 * np.std(obs), 1e-08) for p in (center, design @ coef)]
            models[key] = (load, knot, center, coef, scales)
    return models


def moving_mean(x, width):
    finite = np.isfinite(x)
    sums = np.r_[0.0, np.cumsum(np.where(finite, x, 0))]
    counts = np.r_[0, np.cumsum(finite)]
    result = np.full(len(x), np.nan)
    result[width - 1:] = np.where(counts[width:] - counts[:-width] == width, (sums[width:] - sums[:-width]) / width, np.nan)
    return result


def signals(case, models, healthy=False, observations=None):
    t, data = observations if observations is not None else read(case, healthy)
    designs = {}
    signals = {}
    for key, (load, knot, _, coef, scale) in models.items():
        if load not in data or key not in data:
            continue
        if load not in designs:
            designs[load] = features(data[load], knot)
        residual = (data[key] - designs[load] @ coef) / scale[1]
        short = moving_mean(residual, 10)
        reference = moving_mean(residual, 80)
        delta = np.full(len(t), np.nan)
        delta[10:] = short[10:] - reference[:-10]
        prefix = residual[:120]
        prefix = prefix[np.isfinite(prefix)]
        anchored = np.full_like(short, np.nan)
        if len(prefix) >= 45:
            center = np.median(prefix)
            anchored = (short - center) / max(np.quantile(abs(prefix - center), 0.95), 0.05)
        signals[key] = (residual, delta, anchored)
    return (t, signals)


def system_scores(case, models, scales, observations=None):
    times, channels = signals(case, models, observations=observations)
    scores = np.full((3, len(times)), -np.inf)
    for name, (level, change, anchored) in channels.items():
        if name not in scales:
            continue
        absolute = np.abs(level)
        shift = np.abs(change) / scales[name][0]
        for j, x in enumerate((absolute, shift, abs(anchored) / scales[name][1])):
            x = np.where(np.isfinite(x), x, -np.inf)
            sustained = np.minimum.reduce((x[:-2], x[1:-1], x[2:]))
            scores[j, 2:] = np.maximum(scores[j, 2:], sustained)
    scores[:, :122] = -np.inf
    return (times, scores)


def metric_parameters(healthy, keys, coverage):
    parameters = {}
    for k in keys:
        parts = [d[k] for d in healthy if k in d]
        if coverage and sum((np.isfinite(a).sum() >= 60 for a in parts)) < 4:
            continue
        v = np.concatenate(parts)
        v = v[np.isfinite(v)]
        if len(v) > 60 and (coverage or np.std(v) > 1e-08):
            median = np.median(v)
            parameters[k] = (median, max(np.quantile(abs(v - median), 0.95), 0.01 * np.std(v), 1e-08))
    return parameters


def metric_features(t, d, parameters, coverage):
    features = []
    schema = []
    for kind in (*TARGETS, 'workload'):
        group = []
        available = np.zeros(len(t))
        for k, (median, scale) in parameters.items():
            if k not in d or k.rsplit('_', 1)[-1] != kind:
                continue
            z = (d[k] - median) / scale
            pre = z[:120][np.isfinite(z[:120])]
            if len(pre) >= 45:
                available += np.isfinite(z)
                group.append(np.nan_to_num(z - np.median(pre), nan=0.0))
        matrix = np.stack(group) if group else np.zeros((1, len(t)))
        for label, series in (('max', matrix.max(axis=0)), ('min', matrix.min(axis=0)), ('mean_abs', abs(matrix).mean(axis=0))):
            features.append(np.sign(series) * np.log1p(abs(series)))
            schema.append(kind + '_' + label)
        if coverage:
            total = sum((k.rsplit('_', 1)[-1] == kind for k in parameters))
            features.append(available / max(1, total))
            schema.append(kind + '_coverage')
    return (np.asarray(features, dtype='float32').T, schema)


class AttentionDetector(nn.Module):

    def __init__(self, features, hidden=16):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden, num_layers=2, bidirectional=True, batch_first=True)
        self.key = nn.Linear(2 * hidden, hidden)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.energy = nn.Linear(hidden, 1, bias=False)
        self.decoder = nn.LSTMCell(2 * hidden, hidden)
        self.logits = nn.Linear(hidden, 2)

    def forward(self, x):
        enc, _ = self.encoder(x)
        keys = self.key(enc)
        h = enc.new_zeros(len(x), self.decoder.hidden_size)
        c = torch.zeros_like(h)
        for _ in range(x.shape[1]):
            weights = self.energy(torch.tanh(keys + self.query(h)[:, None])).softmax(dim=1)
            h, c = self.decoder((weights * enc).sum(dim=1), (h, c))
        return self.logits(h)
