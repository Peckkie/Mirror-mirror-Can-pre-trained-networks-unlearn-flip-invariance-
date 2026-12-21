"""Table 8 of the paper: flip consistency of EfficientNet-B5 on the ultrasound test sets. Forward passes only.

Flip consistency of an image x is cos(f(x), f(flip(x))), where f gives the globally average-pooled penultimate features
and flip(x) is the exact horizontal mirror of x. 1 means that the features do not change under the flip.
Images are loaded as in training: resized to 456 x 456 and scaled to [0, 1].

Models, in the folder layout of training/scripts (--save_dir is SAVE_DIR of config.sh):
    backbone_imagenet              EfficientNet-B5 with ImageNet weights
    backbone_unlearned             backbone of the unlearning stage    EffNetB5/unlearning_stage/R2_B4-B7/model.h5
    backbone_C2                    backbone of the C2 auxiliary stage   EffNetB5/C2_stage1/R2_B4-B7/model.h5
    {original,unlearned,C1,C2}_seed{1,2,3}   the fine-tuned models of Table 3, R2/model.h5 of each run
Missing models are skipped.

Statistics: per model the mean and SD over images; for the fine-tuned models also the mean and SD over the seeds of
the per-model mean. Each paired difference is tested with the Wilcoxon signed-rank test, and its 95% CI comes from a
case-level bootstrap (2,000 resamples of patients, seed 2026). For the fine-tuned models the per-image differences
are first averaged over the three seed pairs.

    python flip_consistency.py --test_csv splits/test_lab.csv --save_dir /path/to/outputs --out results/flip_lab
    python flip_consistency.py --per_image results/flip_lab/per_image.csv --out results/flip_lab   (statistics only)
"""
import argparse
import os

import numpy as np
import pandas as pd

SEEDS = (1, 2, 3)
FINE_TUNED = {'original': 'original', 'unlearned': 'unlearned_B4-B7', 'C1': 'C1_extended', 'C2': 'C2_nonflip'}
BACKBONES = {'backbone_unlearned': 'unlearning_stage/R2_B4-B7/model.h5', 'backbone_C2': 'C2_stage1/R2_B4-B7/model.h5'}
BACKBONE_PAIRS = [('backbone_imagenet', 'backbone_unlearned'), ('backbone_imagenet', 'backbone_C2'),
                  ('backbone_C2', 'backbone_unlearned')]
FINE_TUNED_PAIRS = [('original', 'unlearned'), ('original', 'C1'), ('original', 'C2'), ('C1', 'unlearned'),
                    ('C2', 'unlearned')]
IMAGE_SIZE, N_BOOT, BOOT_SEED = 456, 2000, 2026


def feature_model(name, path):
    import efficientnet.tfkeras as efn
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import GlobalAveragePooling2D
    from tensorflow.keras.models import load_model
    if name == 'backbone_imagenet':
        backbone = efn.EfficientNetB5(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
        return Model(backbone.input, GlobalAveragePooling2D()(backbone.output))
    model = load_model(path, compile=False)
    if name.startswith('backbone_'):  # the backbone of a stage-1 model, as stage 2 uses it
        image = Input((IMAGE_SIZE, IMAGE_SIZE, 3))
        return Model(image, GlobalAveragePooling2D()(model.get_layer('efficientnet-b5')(image)))
    pooling = [layer for layer in model.layers if isinstance(layer, GlobalAveragePooling2D)][-1]
    return Model(model.input, pooling.output)


def flip_consistency(model, paths, batch_size, label):
    from tensorflow.keras.preprocessing import image
    out = []
    for i in range(0, len(paths), batch_size):
        x = np.stack([image.img_to_array(image.load_img(p, target_size=(IMAGE_SIZE, IMAGE_SIZE)))
                      for p in paths[i:i + batch_size]]) / 255.
        f, f_flip = model.predict(x, verbose=0), model.predict(x[:, :, ::-1, :], verbose=0)
        out.extend(np.sum(f * f_flip, 1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(f_flip, axis=1) + 1e-12))
        print(f'\r  {label}: {min(i + batch_size, len(paths))}/{len(paths)}', end='', flush=True)
    print()
    return np.array(out)


def compute(args):
    test = pd.read_csv(args.test_csv)
    paths = test['Path Crop'].tolist()
    models = {'backbone_imagenet': None}
    models.update({name: os.path.join(args.save_dir, 'EffNetB5', rel) for name, rel in BACKBONES.items()})
    models.update({f'{m}_seed{k}': os.path.join(args.save_dir, 'EffNetB5', folder, f'seed{k}', 'R2', 'model.h5')
                   for m, folder in FINE_TUNED.items() for k in SEEDS})
    per_image = pd.DataFrame({'case': test['Case'].values})
    for name, path in models.items():
        if path is not None and not os.path.exists(path):
            print(f'  {name}: skipped, {path} not found')
            continue
        per_image[name] = flip_consistency(feature_model(name, path), paths, args.batch_size, name)
        per_image.to_csv(os.path.join(args.out, 'per_image.csv'), index=False)  # saved after each model
    return per_image


def statistics(per_image, out):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(BOOT_SEED)
    cases = per_image['case'].values
    unique = np.unique(cases)
    rows_of = {c: np.flatnonzero(cases == c) for c in unique}

    def resample():
        return np.concatenate([rows_of[c] for c in rng.choice(unique, len(unique))])

    models = [c for c in per_image if c != 'case']
    summary = pd.DataFrame([{'model': m, 'mean': per_image[m].mean(), 'sd': per_image[m].std(ddof=1),
                             'median': per_image[m].median()} for m in models])
    pairs = []
    for a, b in BACKBONE_PAIRS:
        if a in per_image and b in per_image:
            d = (per_image[b] - per_image[a]).values
            boot = [d[resample()].mean() for _ in range(N_BOOT)]
            pairs.append({'reference': a, 'compared': b, 'difference': d.mean(), 'ci_low': np.percentile(boot, 2.5),
                          'ci_high': np.percentile(boot, 97.5), 'share_lower': (d < 0).mean(),
                          'wilcoxon_p': wilcoxon(per_image[a], per_image[b]).pvalue})
    draws = [resample() for _ in range(N_BOOT)]  # one set of resamples for all fine-tuned comparisons
    for a, b in FINE_TUNED_PAIRS:
        if not all(f'{m}_seed{k}' in per_image for m in (a, b) for k in SEEDS):
            continue
        d = np.mean([(per_image[f'{b}_seed{k}'] - per_image[f'{a}_seed{k}']).values for k in SEEDS], axis=0)
        boot = [d[i].mean() for i in draws]
        mean_a = [per_image[f'{a}_seed{k}'].mean() for k in SEEDS]
        mean_b = [per_image[f'{b}_seed{k}'].mean() for k in SEEDS]
        pairs.append({'reference': f'{a} (seeds {SEEDS[0]}-{SEEDS[-1]})', 'compared': f'{b} (seeds {SEEDS[0]}-{SEEDS[-1]})',
                      'difference': d.mean(), 'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
                      'share_lower': (d < 0).mean(), 'wilcoxon_p': wilcoxon(d).pvalue,
                      'reference_mean_over_seeds': np.mean(mean_a), 'reference_sd_over_seeds': np.std(mean_a, ddof=1),
                      'compared_mean_over_seeds': np.mean(mean_b), 'compared_sd_over_seeds': np.std(mean_b, ddof=1)})
    pairs = pd.DataFrame(pairs)
    summary.to_csv(os.path.join(out, 'summary.csv'), index=False)
    pairs.to_csv(os.path.join(out, 'differences.csv'), index=False)
    pd.set_option('display.width', 220)
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print()
    print(pairs.to_string(index=False, float_format=lambda v: f'{v:.4g}'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--test_csv', help='test set from data_preparation/make_ultrasound_splits.py')
    ap.add_argument('--save_dir', help='SAVE_DIR of training/config.sh')
    ap.add_argument('--per_image', help='per_image.csv of an earlier run: compute the statistics only')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.per_image:
        per_image = pd.read_csv(args.per_image)
    else:
        if not (args.test_csv and args.save_dir):
            ap.error('give --test_csv and --save_dir, or --per_image')
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        per_image = compute(args)
    statistics(per_image, args.out)


if __name__ == '__main__':
    main()
