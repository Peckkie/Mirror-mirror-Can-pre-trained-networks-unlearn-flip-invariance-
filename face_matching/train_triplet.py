"""
Train a face encoder with triplet loss, from ImageNet weights (original) or from the unlearning model (unlearned).

Writes to --out_dir: encoder.weights.h5 (after the last epoch, used in the paper), best.weights.h5 (highest accuracy
on the validation triplets) and tensorboard/.
"""
import argparse
import os
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--faces_dir', type=Path, required=True, help='output of prepare_faces.py')
    ap.add_argument('--init', choices=['original', 'unlearned'], required=True)
    ap.add_argument('--checkpoint', help='stage-1 model.h5, needed for --init unlearned')
    ap.add_argument('--out_dir', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batchsize', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--margin', type=float, default=1.0)
    ap.add_argument('--pixels', choices=['raw', 'scaled'], default='scaled', help='0 to 255, or -1 to 1 (paper)')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    if args.init == 'unlearned' and not args.checkpoint:
        ap.error('--init unlearned needs --checkpoint')
    return args


def main():
    args = parse_args()
    os.environ['CUDA_DEVICE_ORDER'], os.environ['CUDA_VISIBLE_DEVICES'] = 'PCI_BUS_ID', args.gpu
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    from encoder import build_encoder, read_batch

    triplets = pd.read_csv(args.faces_dir / 'triplets.csv')
    encoder = build_encoder(args.init, args.checkpoint)
    # the learning rate falls to 0 along a cosine and starts again, after 1000, 2000, 4000, ... steps
    rate = tf.keras.optimizers.schedules.CosineDecayRestarts(args.lr, first_decay_steps=1000)
    optimizer = tf.keras.optimizers.Adam(rate)

    def batches(subset):
        rows = triplets.loc[triplets.subset == subset, ['anchor', 'positive', 'negative']].values
        for i in range(0, len(rows), args.batchsize):
            yield [read_batch([args.faces_dir / p for p in column], args.pixels) for column in rows[i:i + args.batchsize].T]

    def squared_distances(anchor, positive, negative):
        # training=False as in the experiment: no dropout, and batch normalization keeps its stored statistics
        a, p, n = (encoder(x, training=False) for x in (anchor, positive, negative))
        return tf.reduce_sum((a - p) ** 2, axis=-1), tf.reduce_sum((a - n) ** 2, axis=-1)

    @tf.function
    def train_step(anchor, positive, negative):
        with tf.GradientTape() as tape:
            same, different = squared_distances(anchor, positive, negative)
            loss = tf.reduce_mean(tf.maximum(same - different + args.margin, 0.0))
        gradients = tape.gradient(loss, encoder.trainable_variables)
        optimizer.apply_gradients(zip(gradients, encoder.trainable_variables))
        return loss

    distances = tf.function(squared_distances)

    def validation_accuracy():
        """Share of pairs on the right side of the margin: same person below it, different person above it."""
        same, different = (np.concatenate(d) for d in zip(*[distances(*batch) for batch in batches('val')]))
        return np.mean([same < args.margin, different > args.margin])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = tf.summary.create_file_writer(str(args.out_dir / 'tensorboard'))
    step, best = 0, 0.0
    for epoch in range(1, args.epochs + 1):
        losses = []
        for batch in batches('train'):
            losses.append(float(train_step(*batch)))
            if step % 100 == 0:
                accuracy = validation_accuracy()
                with log.as_default():
                    tf.summary.scalar('train loss', losses[-1], step)
                    tf.summary.scalar('validation accuracy', accuracy, step)
                if accuracy >= best:
                    best = accuracy
                    encoder.save_weights(str(args.out_dir / 'best.weights.h5'))
            step += 1
        print(f'epoch {epoch}: loss {np.mean(losses):.4f}, best validation accuracy {best:.4f}', flush=True)
    encoder.save_weights(str(args.out_dir / 'encoder.weights.h5'))


if __name__ == '__main__':
    main()
