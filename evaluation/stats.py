"""Shared by the evaluation scripts: prediction files, the metrics of the paper and the case-level bootstrap."""
import os

import numpy as np
import pandas as pd

CLASSES = ['AB01', 'AB02', 'AB03', 'AB04', 'AB05', 'AB06', 'AB07', 'AB081', 'AB082', 'AB083', 'AB09', 'AB10', 'AB11',
           'AB12', 'Normal']  # the order of the 15 outputs: class_indices of the training generator
NORMAL = CLASSES.index('Normal')
TEST_SETS = ('laboratory', 'field')  # this order matters: both test sets draw from one random generator
EFFNET_MODELS = ('original', 'unlearned', 'C1', 'C2')
SEEDS = (1, 2, 3)
SINGLE_RUNS = ('resnet152v2', 'vitl32')
COMPARISONS = [('unlearned', 'original'), ('C1', 'original'), ('C2', 'original'), ('unlearned', 'C1'), ('unlearned', 'C2')]
N_BOOT, BOOT_SEED = 2000, 2026


def effnet_file(pred_dir, test_set, model, seed):
    return os.path.join(pred_dir, test_set, f'effnetb5_{model}_seed{seed}.csv')


def single_file(pred_dir, test_set, backbone, model):
    return os.path.join(pred_dir, test_set, f'{backbone}_{model}.csv')


def read_predictions(path):
    """A file of predict.py. Returns the case of each image, the true class (index) and the 15 probabilities."""
    d = pd.read_csv(path, keep_default_na=False)
    y = np.array([CLASSES.index(c) for c in d['ground_truth']])
    return d['case'].values, y, d[[f'p_{c}' for c in CLASSES]].values.astype(float)


def read_runs(files):
    """{key: path} -> case, true class and {key: probabilities}. The files must list the same images in the same order."""
    case, y, probs = None, None, {}
    for key, path in files.items():
        c, t, p = read_predictions(path)
        if case is None:
            case, y = c, t
        if not (np.array_equal(c, case) and np.array_equal(t, y)):
            raise ValueError(f'{path}: the images or their order differ from the other files')
        probs[key] = p
    return case, y, probs


def classification_metrics(y, pred):
    """Metrics of Tables 2 to 7, from the true and the predicted class indices.

    Precision, recall and F1 are macro-averaged over the classes that occur in y or in pred, with 0 for a class that is
    never predicted or never true (sklearn classification_report, zero_division=0). Balanced accuracy is the mean recall
    over the classes that occur in y. Sensitivity and specificity refer to the Normal versus Abnormal decision.
    """
    k = len(CLASSES)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp, true, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(predicted > 0, tp / predicted, 0.)
        recall = np.where(true > 0, tp / true, 0.)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.)
    used = (true > 0) | (predicted > 0)
    abnormal, called_abnormal = y != NORMAL, pred != NORMAL
    return {'accuracy': (y == pred).mean(),
            'macro_precision': precision[used].mean(),
            'macro_recall': recall[used].mean(),
            'macro_f1': f1[used].mean(),
            'balanced_accuracy': recall[true > 0].mean(),
            'abnormal_sensitivity': (abnormal & called_abnormal).sum() / max(abnormal.sum(), 1),
            'specificity': (~abnormal & ~called_abnormal).sum() / max((~abnormal).sum(), 1)}


def abnormality_score(probs):
    """Log-odds of Abnormal: log(sum of the 14 abnormal probabilities) - log P(Normal)."""
    abnormal = np.delete(probs, NORMAL, axis=1).sum(1)
    with np.errstate(divide='ignore'):
        return np.clip(np.log(abnormal) - np.log(probs[:, NORMAL]), -1e6, 1e6)


def case_rows(case):
    """Row numbers of each patient, patients in sorted order."""
    cases, inverse = np.unique(case, return_inverse=True)
    return [np.flatnonzero(inverse == i) for i in range(len(cases))]


def bootstrap_draws(rng, n_cases, n_boot=N_BOOT):
    """Patients drawn with replacement, n_boot times. Every model of a comparison uses the same draws."""
    return [rng.integers(0, n_cases, n_cases) for _ in range(n_boot)]


def mcnemar_p(correct_a, correct_b):
    """Exact McNemar test on per-image correctness: two-sided binomial test of the discordant images."""
    try:
        from scipy.stats import binomtest
        test = lambda k, n: binomtest(k, n, 0.5).pvalue
    except ImportError:  # scipy < 1.7
        from scipy.stats import binom_test as test
    only_a, only_b = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    return only_a, only_b, (test(min(only_a, only_b), only_a + only_b) if only_a + only_b else 1.0)


def interval(values):
    """95% percentile interval."""
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi, 'Yes' if lo > 0 or hi < 0 else 'No'
