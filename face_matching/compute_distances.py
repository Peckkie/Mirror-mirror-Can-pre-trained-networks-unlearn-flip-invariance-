"""
Euclidean distance between the two faces of every test pair.

Writes pairs.csv with one more column, distance, to --out_csv.
"""
import argparse
import os
from pathlib import Path

# Values of the test images in the paper: not the same for the two encoders, see README.md
PIXELS = {'original': 'raw', 'unlearned': 'scaled'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--faces_dir', type=Path, required=True, help='output of prepare_faces.py')
    ap.add_argument('--init', choices=['original', 'unlearned'], required=True)
    ap.add_argument('--weights', required=True, help='encoder.weights.h5 of train_triplet.py')
    ap.add_argument('--out_csv', type=Path, required=True)
    ap.add_argument('--pixels', choices=['raw', 'scaled'], help='0 to 255, or -1 to 1. Default: as in the paper')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_DEVICE_ORDER'], os.environ['CUDA_VISIBLE_DEVICES'] = 'PCI_BUS_ID', args.gpu
    import numpy as np
    import pandas as pd

    from encoder import build_encoder, read_batch

    encoder = build_encoder(args.init)
    encoder.load_weights(args.weights)
    pairs = pd.read_csv(args.faces_dir / 'pairs.csv')
    images = sorted(set(pairs.image1) | set(pairs.image2))
    pixels = args.pixels or PIXELS[args.init]
    batches = (read_batch([args.faces_dir / p for p in images[i:i + 8]], pixels) for i in range(0, len(images), 8))
    codes = np.concatenate([encoder.predict(batch, verbose=0) for batch in batches])
    row = {name: i for i, name in enumerate(images)}
    difference = codes[pairs.image1.map(row)] - codes[pairs.image2.map(row)]
    pairs['distance'] = np.sqrt((difference ** 2).sum(axis=1))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out_csv, index=False)
    print(pairs.groupby('same').distance.agg(['count', 'mean', 'std']))


if __name__ == '__main__':
    main()
