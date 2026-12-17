"""Make the mini-ImageNet list of the unlearning stage: which image gets which label, and in which subset.

In every class, half of the images get cls=TRUE (second image of the pair not flipped) and half get cls=FALSE (second
image flipped). Each half is split 70/20/10 into train, val and test. With 100 classes of 600 images this gives
42,000 / 12,000 / 6,000 images. The pairs themselves are made during training, see training/data/pairs.py.

mini_imagenet_pairs.csv in this folder is the list that was used in the paper. It was sampled once, without a fixed seed
for the split, so this script follows the same rule but gives a different list. Use it for a new split or new images.
"""
import argparse
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--image_dir', required=True, help='folder with {train,val,test}/<class>/<image>')
    p.add_argument('--out', required=True, help='CSV to write')
    p.add_argument('--seed', type=int, default=0, help='seed of the train/val/test split')
    args = p.parse_args()

    rows = []
    for part in ('train', 'val', 'test'):  # the class split of mini-ImageNet; all 100 classes are used in every subset
        for label in sorted(os.listdir(os.path.join(args.image_dir, part))):
            folder = os.path.join(args.image_dir, part, label)
            if os.path.isdir(folder):
                rows += [(f'{part}/{label}/{name}', label) for name in sorted(os.listdir(folder))]
    images = pd.DataFrame(rows, columns=['img_path', 'label'])

    parts = []
    for _, group in images.groupby('label'):
        true = group.sample(frac=0.5, random_state=200)
        for cls, half in (('TRUE', true), ('FALSE', group.drop(true.index))):
            half = half.sample(frac=1, random_state=args.seed)
            n_train, n_val = round(0.7 * len(half)), round(0.2 * len(half))
            half['cls'] = cls
            half['subset'] = ['train'] * n_train + ['val'] * n_val + ['test'] * (len(half) - n_train - n_val)
            parts.append(half)
    pairs = pd.concat(parts, ignore_index=True)[['img_path', 'cls', 'subset']]
    pairs.to_csv(args.out, index=False)
    print(pairs.groupby(['subset', 'cls']).size())
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
