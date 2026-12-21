"""Section C of S1 Appendix (Tables C, D and E): ROC and precision-recall analysis of the Normal versus Abnormal decision.

Score of an image: the log-odds of Abnormal, log(sum of the 14 abnormal probabilities) - log P(Normal). It ranks the
images as 1 - P(Normal) does, without the ties that single-precision rounding gives to probabilities close to 0 or 1.
Abnormal is the positive class; PR-AUC is the average precision.
Sensitivity at matched specificity: the highest sensitivity at which the specificity is not below that of the original
model of the same seed at its default operating point (the top-1 class is not Normal).

Input: the prediction files of predict.py, laid out as for compare_models.py.
Output, in --out:
    effnetb5_per_seed.csv        every EfficientNet-B5 run
    effnetb5_summary.csv         mean and SD over the three seeds (Table C)
    effnetb5_differences.csv     paired differences, averaged over the seed pairs, with 95% CI (Table D)
    single_runs.csv              ResNet-152V2 and ViT-L/32, unlearned minus original, with 95% CI (Table E)

Bootstrap as in compare_models.py: 2,000 resamples of patients, the same resamples for all models of a test set,
EfficientNet-B5 from one generator (seed 2026, laboratory set first), each single-run backbone and test set from its own
generator with seed 2026. A resample with only one of the two classes is left out.

    python roc_pr.py --pred_dir predictions --out results
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from stats import (BOOT_SEED, COMPARISONS, EFFNET_MODELS, NORMAL, SEEDS, SINGLE_RUNS, TEST_SETS, abnormality_score,
                   bootstrap_draws, case_rows, effnet_file, interval, read_runs, single_file)

AREAS = {'roc_auc': roc_auc_score, 'pr_auc': average_precision_score}


def resampled_areas(y, scores, rows, draws):
    """{(key, area): list over the resamples that contain both classes}"""
    out = {(key, a): [] for key in scores for a in AREAS}
    for draw in draws:
        i = np.concatenate([rows[j] for j in draw])
        if y[i].min() == y[i].max():
            continue
        for key, s in scores.items():
            for a, f in AREAS.items():
                out[key, a].append(f(y[i], s[i]))
    return out


def effnet(pred_dir, rng, per_seed, summary, differences):
    for test_set in TEST_SETS:
        files = {(m, k): effnet_file(pred_dir, test_set, m, k) for m in EFFNET_MODELS for k in SEEDS}
        if not all(os.path.exists(f) for f in files.values()):
            print(f'EfficientNet-B5, {test_set}: skipped, files missing')
            continue
        case, cls, probs = read_runs(files)
        y = (cls != NORMAL).astype(int)
        scores = {key: abnormality_score(p) for key, p in probs.items()}
        called = {key: p.argmax(1) != NORMAL for key, p in probs.items()}
        spec = {key: (~c)[y == 0].mean() for key, c in called.items()}

        runs = {}
        for (m, k), s in scores.items():
            fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
            runs[m, k] = {name: f(y, s) for name, f in AREAS.items()}
            runs[m, k]['sens_at_original_spec'] = (np.nan if m == 'original'
                                                    else tpr[1 - fpr >= spec['original', k] - 1e-12].max())
            runs[m, k]['abnormal_sensitivity'] = called[m, k][y == 1].mean()
            runs[m, k]['specificity'] = spec[m, k]
            per_seed.append({'test_set': test_set, 'model': m, 'seed': k, **runs[m, k]})
        for m in EFFNET_MODELS:
            v = pd.DataFrame([runs[m, k] for k in SEEDS])
            summary.append({'test_set': test_set, 'model': m,
                            'roc_auc_mean': v.roc_auc.mean(), 'roc_auc_sd': v.roc_auc.std(ddof=1),
                            'pr_auc_mean': v.pr_auc.mean(), 'pr_auc_sd': v.pr_auc.std(ddof=1),
                            'sens_at_original_spec_mean': v.sens_at_original_spec.mean(),
                            'abnormal_sensitivity_mean': v.abnormal_sensitivity.mean()})

        rows = case_rows(case)
        boot = resampled_areas(y, scores, rows, bootstrap_draws(rng, len(rows)))
        mean_boot = {(m, a): np.mean([boot[(m, k), a] for k in SEEDS], axis=0) for m in EFFNET_MODELS for a in AREAS}
        print(f'EfficientNet-B5, {test_set}: {len(y)} images ({y.sum()} abnormal), {len(rows)} cases, '
              f'{len(boot[(EFFNET_MODELS[0], SEEDS[0]), "roc_auc"])} resamples with both classes')
        for a_model, b_model in COMPARISONS:
            for a in AREAS:
                delta = [runs[a_model, k][a] - runs[b_model, k][a] for k in SEEDS]
                lo, hi, significant = interval(mean_boot[a_model, a] - mean_boot[b_model, a])
                differences.append({'test_set': test_set, 'comparison': f'{a_model} - {b_model}', 'measure': a,
                                    'difference': np.mean(delta), 'seed_pairs_higher': f'{sum(d > 0 for d in delta)}/{len(SEEDS)}',
                                    'ci_low': lo, 'ci_high': hi, 'significant': significant})


def single_runs(pred_dir, single):
    for backbone in SINGLE_RUNS:
        for test_set in TEST_SETS:
            files = {m: single_file(pred_dir, test_set, backbone, m) for m in ('original', 'unlearned')}
            if not all(os.path.exists(f) for f in files.values()):
                print(f'{backbone}, {test_set}: skipped, files missing')
                continue
            case, cls, probs = read_runs(files)
            y = (cls != NORMAL).astype(int)
            scores = {m: abnormality_score(p) for m, p in probs.items()}
            rows = case_rows(case)
            boot = resampled_areas(y, scores, rows, bootstrap_draws(np.random.default_rng(BOOT_SEED), len(rows)))
            for a, f in AREAS.items():
                o, u = f(y, scores['original']), f(y, scores['unlearned'])
                lo, hi, significant = interval(np.array(boot['unlearned', a]) - np.array(boot['original', a]))
                single.append({'backbone': backbone, 'test_set': test_set, 'measure': a, 'original': o, 'unlearned': u,
                               'difference': u - o, 'ci_low': lo, 'ci_high': hi, 'significant': significant})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--out', default='results')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per_seed, summary, differences, single = [], [], [], []
    effnet(args.pred_dir, np.random.default_rng(BOOT_SEED), per_seed, summary, differences)
    single_runs(args.pred_dir, single)

    pd.set_option('display.width', 200)
    for name, table in [('effnetb5_per_seed', per_seed), ('effnetb5_summary', summary),
                        ('effnetb5_differences', differences), ('single_runs', single)]:
        if table:
            table = pd.DataFrame(table)
            table.to_csv(os.path.join(args.out, name + '.csv'), index=False)
            print(f'\n== {name}\n' + table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\nSaved in {args.out}/')


if __name__ == '__main__':
    main()
