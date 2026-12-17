"""
Face verification metrics from the distances of compute_distances.py, for both encoders and for their difference.

A pair is accepted as the same person when its distance is below a threshold.
  ROC-AUC, EER (equal error rate), and TAR (true accept rate) where the false accept rate (FAR) is 1% and 0.1%.
95% confidence intervals: bootstrap over identities. A pair belongs to the identity of its first image.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def roc_auc(same, different):
    """Chance that a different-person pair has a larger distance than a same-person pair."""
    ranks = rankdata(np.concatenate([same, different]))[len(same):]
    return (ranks.sum() - len(different) * (len(different) + 1) / 2) / (len(same) * len(different))


def equal_error_rate(same, different):
    t = np.unique(np.concatenate([same, different]))
    t = t[np.linspace(0, len(t) - 1, min(len(t), 4000)).astype(int)]
    false_accept = np.searchsorted(np.sort(different), t) / len(different)
    false_reject = 1 - np.searchsorted(np.sort(same), t) / len(same)
    i = np.argmin(np.abs(false_accept - false_reject))
    return (false_accept[i] + false_reject[i]) / 2


def metrics(pairs):
    same, different = (pairs.distance.values[pairs.same.values == s] for s in (1, 0))
    return {
        'ROC-AUC': roc_auc(same, different),
        'EER': equal_error_rate(same, different),
        'TAR at FAR 1%': (same < np.quantile(different, 0.01)).mean(),
        'TAR at FAR 0.1%': (same < np.quantile(different, 0.001)).mean(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--original', required=True, help='distances of the original encoder')
    ap.add_argument('--unlearned', required=True, help='distances of the unlearned encoder')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    data = {name: pd.read_csv(path, dtype={'identity1': str}) for name, path in
            (('original', args.original), ('unlearned', args.unlearned))}
    groups = {name: dict(list(pairs.groupby('identity1'))) for name, pairs in data.items()}
    identities = sorted(groups['original'])
    rng = np.random.default_rng(args.seed)
    values = {name: pd.Series(metrics(pairs)) for name, pairs in data.items()}
    samples = {name: [] for name in data}
    for _ in range(args.bootstrap):
        drawn = rng.choice(identities, len(identities))
        for name in data:
            samples[name].append(metrics(pd.concat([groups[name][i] for i in drawn])))
    samples = {name: pd.DataFrame(rows) for name, rows in samples.items()}
    values['difference'] = values['unlearned'] - values['original']
    samples['difference'] = samples['unlearned'] - samples['original']

    for name in values:
        print(name)
        for metric, value in values[name].items():
            low, high = np.percentile(samples[name][metric], [2.5, 97.5])
            print(f'  {metric:16s} {value:7.4f}   95% CI {low:7.4f} to {high:7.4f}')


if __name__ == '__main__':
    main()
