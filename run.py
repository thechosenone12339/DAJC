"""Run one chronological split without access to project-specific caches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from detectors import (AttentionDetector, OFFSETS, fit, read, metric_parameters,
                       metric_features, signals, system_scores)
from calibration import calibrate, replay, screen, smooth

HERE = Path(__file__).resolve().parent


def fit_training(cases):
    models = fit(cases)
    samples = [read(c, True)[1] for c in cases]
    params = metric_parameters(samples, sorted(set.union(*map(set, samples))), True)
    buffers = {}
    for case in cases:
        _, channels = signals(case, models, True)
        for key, (_, change, level) in channels.items():
            for dst, series in zip(buffers.setdefault(key, ([], [])), (change, level)):
                tail = series[122:]
                dst.extend(abs(tail[np.isfinite(tail)]))
    scales = {key: [max(float(np.quantile(v, .99)), .05) for v in pair]
              for key, pair in buffers.items() if min(map(len, pair)) >= 60}
    return models, scales, params


def prepare(case, fitted):
    models, scales, params = fitted
    t, data = read(case)
    residual = system_scores(case, models, scales, observations=(t, data))[1][2]
    provisional = metric_features(t, data, params, True)[0]

    def drift(start):
        a = provisional[start:start + 120]
        return np.abs(np.median(a[:60], 0) - np.median(a[60:], 0)).sum()

    start = min((180, 120, 0), key=drift)
    adjusted = {k: (m, max(v, .2 * abs(m), 1 if k.endswith('_socket') else 1e-8))
                for k, (m, v) in params.items()}
    x = metric_features(t[start:], {k: a[start:] for k, a in data.items()},
                        adjusted, True)[0]
    return t, residual, torch.from_numpy(np.pad(x, ((start, 0), (0, 0))))


def windows(x, stride):
    end = torch.arange(302, len(x), stride)
    return x[end[:, None] + OFFSETS]


def checkpoints(training, seed):
    torch.manual_seed(seed)
    model = AttentionDetector(32)
    x = torch.cat([windows(features, 5) for _, _, features in training])
    y = torch.from_numpy(np.concatenate([t[302::5] >= 0 for t, _, _ in training])).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    loss = nn.CrossEntropyLoss(weight=len(y) / (2 * torch.bincount(y).float()))
    states = {}
    for epoch in range(1, 9):
        for ix in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            loss(model(x[ix]), y[ix]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        if epoch % 2 == 0:
            states[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return states


@torch.inference_mode()
def predict(rows, state):
    model = AttentionDetector(32)
    model.load_state_dict(state)
    model.eval()
    result = []
    for t, h, x in rows:
        probs = torch.cat([model(batch).softmax(1)[:, 1]
                           for batch in windows(x, 1).split(256)]).numpy()
        result.append((t, h, np.r_[np.full(302, -np.inf), probs]))
    return result


def run(args, system):
    cases = json.loads((HERE / 'cases.json').read_text())[system]
    for case in cases:
        case['root'] = args.data
        path = args.data / ('re2' + system) / (case['id'] + '.parquet')
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f'Unexpected file content: {path}')
    fitted = fit_training(cases[:18])
    print(system, 'preparing training and calibration inputs', flush=True)
    train = [prepare(c, fitted) for c in cases[:18]]
    cal = [prepare(c, fitted) for c in cases[18:30]]
    states = checkpoints(train, args.seed)
    e, width, rows = screen(lambda epoch: predict(cal, states[epoch]))
    config = dict(epoch=e, width=width, **calibrate(rows))
    folder = args.output / f'{system}-{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'config.json').write_text(json.dumps(config, indent=2))
    print(system, 'frozen', config, flush=True)
    test = [prepare(c, fitted) for c in cases[30:]]
    scored = predict(test, states[e])
    results = {}
    for case, (t, h, l) in zip(cases[30:], scored):
        results[case['id']] = replay(t, h, smooth(l, width), config)
    (folder / 'events.json').write_text(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--system', choices=['tt', 'ob', 'ss', 'all'], default='all')
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    records = {}
    for system in (['ss', 'ob', 'tt'] if args.system == 'all' else [args.system]):
        records.update(run(args, system))
    delays = [min(t for t in row['fusion'] if t >= 0)
              for row in records.values() if any(t >= 0 for t in row['fusion'])]
    fp = sum(any(t < 0 for t in row['fusion']) for row in records.values())
    print('runs', len(records), 'TP', len(delays), 'FP', fp,
          'median delay', np.median(delays) if delays else None)
