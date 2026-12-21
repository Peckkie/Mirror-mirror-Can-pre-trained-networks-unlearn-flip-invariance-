"""Manipulation check of the unlearning stage: flip-discrimination accuracy on the held-out test pairs of mini-ImageNet
(EfficientNet-B5 0.909, ResNet-152V2 0.987, ViT-L/32 0.997 in the paper).

The pairs are made as in training (training/data/pairs.py): the main image and its copy are rotated and shifted with
shared random draws (main image up to 30 degrees and 20%, copy up to 50 degrees and 50%), and the copy of a FALSE pair is
flipped left to right. As in the two Keras flows of training (seed 32, no shuffling), the random generator is seeded
with 32 + the batch number before each batch of each view. Prediction: TRUE (not flipped) if the sigmoid output >= 0.5.

    python flip_discrimination.py --model $SAVE_DIR/EffNetB5/unlearning_stage/R2_B4-B7/model.h5 \
        --pairs_csv ../data_preparation/mini_imagenet_pairs.csv --image_dir /path/to/mini-imagenet --out test_pairs.csv
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='model.h5 of the unlearning stage')
    ap.add_argument('--pairs_csv', required=True)
    ap.add_argument('--image_dir', default='', help='folder that the image paths in the CSV start from')
    ap.add_argument('--subset', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--out', required=True, help='CSV with the prediction of each pair')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=32)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    for package in ('efficientnet.tfkeras', 'vit_keras.vit'):
        try:
            __import__(package)
        except ImportError:
            pass
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    main_view = ImageDataGenerator(rotation_range=30, width_shift_range=0.2, height_shift_range=0.2)
    copy_view = ImageDataGenerator(rotation_range=50, width_shift_range=0.5, height_shift_range=0.5)
    pairs = pd.read_csv(args.pairs_csv, dtype=str)
    pairs = pairs[pairs['subset'] == args.subset].reset_index(drop=True)
    model = load_model(args.model, compile=False)
    size = model.inputs[0].shape[1]

    label = (pairs['cls'].str.strip().str.lower() == 'true').astype(int).values
    prob = np.zeros(len(pairs))
    for start in range(0, len(pairs), args.batch_size):
        rows = range(start, min(start + args.batch_size, len(pairs)))
        raw = [image.img_to_array(image.load_img(os.path.join(args.image_dir, pairs.at[r, 'img_path']),
                                                 target_size=(size, size))) for r in rows]
        batch = start // args.batch_size
        np.random.seed(args.seed + batch)
        main = np.stack([main_view.apply_transform(x, main_view.get_random_transform(x.shape)) for x in raw]) / 255.
        np.random.seed(args.seed + batch)
        copy = np.stack([copy_view.apply_transform(x, copy_view.get_random_transform(x.shape)) for x in raw]) / 255.
        y = label[start:start + len(raw)]
        copy = np.where(y.reshape(-1, 1, 1, 1) == 0, copy[:, :, ::-1, :], copy)  # FALSE: the copy is flipped
        prob[start:start + len(raw)] = model.predict([main, copy], verbose=0).reshape(-1)
        done = start + len(raw)
        print(f'\r  {done}/{len(pairs)}  accuracy {np.mean((prob[:done] >= 0.5) == label[:done]):.4f}', end='', flush=True)
    print()

    out = pd.DataFrame({'img_path': pairs['img_path'], 'label': label, 'prob_not_flipped': prob,
                        'prediction': (prob >= 0.5).astype(int)})
    out['correct'] = (out['prediction'] == out['label']).astype(int)
    out.to_csv(args.out, index=False)
    print(f'flip-discrimination accuracy {out.correct.mean():.4f} on {len(out)} {args.subset} pairs -> {args.out}')


if __name__ == '__main__':
    main()
