"""Tables 3, 4, 5, 7 and F of the paper: classification metrics of the ultrasound models, paired differences with
case-level bootstrap intervals, and exact McNemar tests.

Input: the prediction files of predict.py, one folder per test set.
    <pred_dir>/laboratory/effnetb5_original_seed1.csv ... effnetb5_C2_seed3.csv   EfficientNet-B5, models x seeds 1 to 3
    <pred_dir>/laboratory/resnet152v2_original.csv, resnet152v2_unlearned.csv      single runs
    <pred_dir>/laboratory/vitl32_original.csv, vitl32_unlearned.csv
    <pred_dir>/field/                                                              the same file names
A backbone whose files are missing is skipped.

Output, in --out:
    per_run.csv                  every model and run (Table F, and the single runs of Tables 2, 5 and 6)
    effnetb5_summary.csv         mean and SD over the three seeds (Table 3)
    effnetb5_differences.csv     paired differences, averaged over the seed pairs, with 95% CI (Tables 4 and 7)
    mcnemar.csv                  exact McNemar test of each seed pair and of each single run
    single_run_differences.csv   unlearned minus original for ResNet-152V2 and ViT-L/32, with 95% CI (Table 5)

Bootstrap: 2,000 resamples of patients; within a test set, all models are evaluated on the same resamples.
EfficientNet-B5 draws from one generator (seed 2026), laboratory set first; each single-run backbone and test set
starts its own generator with seed 2026.

    python compare_models.py --pred_dir predictions --out results
"""
import argparse
import os

import numpy as np
import pandas as pd

from stats import (BOOT_SEED, COMPARISONS, EFFNET_MODELS, SEEDS, SINGLE_RUNS, TEST_SETS, bootstrap_draws, case_rows,
                   classification_metrics, effnet_file, interval, mcnemar_p, read_runs, single_file)

METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'balanced_accuracy', 'abnormal_sensitivity',
           'specificity')
DIFFERENCE_METRICS = ('accuracy', 'macro_f1', 'balanced_accuracy', 'abnormal_sensitivity', 'specificity')


def resampled_metrics(y, preds, rows, draws):
    """{key: list of metric dicts, one per resample}"""
    out = {key: [] for key in preds}
    for draw in draws:
        i = np.concatenate([rows[j] for j in draw])
        for key, pred in preds.items():
            out[key].append(classification_metrics(y[i], pred[i]))
    return out


def effnet(pred_dir, rng, per_run, summary, differences, mcnemar):
    for test_set in TEST_SETS:
        files = {(m, k): effnet_file(pred_dir, test_set, m, k) for m in EFFNET_MODELS for k in SEEDS}
        missing = [f for f in files.values() if not os.path.exists(f)]
        if missing:
            print(f'EfficientNet-B5, {test_set}: skipped, {len(missing)} files missing, e.g. {missing[0]}')
            continue
        case, y, probs = read_runs(files)
        preds = {key: p.argmax(1) for key, p in probs.items()}
        full = {key: classification_metrics(y, pred) for key, pred in preds.items()}
        rows = case_rows(case)
        boot = resampled_metrics(y, preds, rows, bootstrap_draws(rng, len(rows)))
        print(f'EfficientNet-B5, {test_set}: {len(y)} images, {len(rows)} cases')

        for (m, k), values in full.items():
            per_run.append({'test_set': test_set, 'backbone': 'EfficientNet-B5', 'model': m, 'seed': k, **values})
        for m in EFFNET_MODELS:
            row = {'test_set': test_set, 'model': m}
            for name in METRICS:
                v = [full[m, k][name] for k in SEEDS]
                row[name + '_mean'], row[name + '_sd'] = np.mean(v), np.std(v, ddof=1)
            summary.append(row)
        for a, b in COMPARISONS:
            for name in DIFFERENCE_METRICS:
                delta = [full[a, k][name] - full[b, k][name] for k in SEEDS]
                resampled = [np.mean([boot[a, k][r][name] - boot[b, k][r][name] for k in SEEDS])
                             for r in range(len(boot[a, SEEDS[0]]))]
                lo, hi, significant = interval(resampled)
                differences.append({'test_set': test_set, 'comparison': f'{a} - {b}', 'metric': name,
                                    'difference': np.mean(delta), 'seed_pairs_higher': f'{sum(d > 0 for d in delta)}/{len(SEEDS)}',
                                    'ci_low': lo, 'ci_high': hi, 'significant': significant})
            for k in SEEDS:
                only_a, only_b, p = mcnemar_p(preds[a, k] == y, preds[b, k] == y)
                mcnemar.append({'test_set': test_set, 'backbone': 'EfficientNet-B5', 'comparison': f'{a} - {b}', 'seed': k,
                                'only_first_correct': only_a, 'only_second_correct': only_b, 'p': p})


def single_runs(pred_dir, per_run, differences, mcnemar):
    for backbone in SINGLE_RUNS:
        for test_set in TEST_SETS:
            files = {m: single_file(pred_dir, test_set, backbone, m) for m in ('original', 'unlearned')}
            if not all(os.path.exists(f) for f in files.values()):
                print(f'{backbone}, {test_set}: skipped, files missing')
                continue
            case, y, probs = read_runs(files)
            preds = {m: p.argmax(1) for m, p in probs.items()}
            full = {m: classification_metrics(y, pred) for m, pred in preds.items()}
            rows = case_rows(case)
            boot = resampled_metrics(y, preds, rows, bootstrap_draws(np.random.default_rng(BOOT_SEED), len(rows)))
            for m, values in full.items():
                per_run.append({'test_set': test_set, 'backbone': backbone, 'model': m, 'seed': '', **values})
            for name in DIFFERENCE_METRICS:
                lo, hi, significant = interval([u[name] - o[name] for u, o in zip(boot['unlearned'], boot['original'])])
                differences.append({'test_set': test_set, 'backbone': backbone, 'metric': name,
                                    'original': full['original'][name], 'unlearned': full['unlearned'][name],
                                    'difference': full['unlearned'][name] - full['original'][name],
                                    'ci_low': lo, 'ci_high': hi, 'significant': significant})
            only_a, only_b, p = mcnemar_p(preds['unlearned'] == y, preds['original'] == y)
            mcnemar.append({'test_set': test_set, 'backbone': backbone, 'comparison': 'unlearned - original', 'seed': '',
                            'only_first_correct': only_a, 'only_second_correct': only_b, 'p': p})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--out', default='results')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per_run, summary, differences, mcnemar, single = [], [], [], [], []
    effnet(args.pred_dir, np.random.default_rng(BOOT_SEED), per_run, summary, differences, mcnemar)
    single_runs(args.pred_dir, per_run, single, mcnemar)

    pd.set_option('display.width', 200)
    for name, table in [('per_run', per_run), ('effnetb5_summary', summary), ('effnetb5_differences', differences),
                        ('mcnemar', mcnemar), ('single_run_differences', single)]:
        if table:
            table = pd.DataFrame(table)
            table.to_csv(os.path.join(args.out, name + '.csv'), index=False)
            print(f'\n== {name}\n' + table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\nSaved in {args.out}/')


if __name__ == '__main__':
    main()
