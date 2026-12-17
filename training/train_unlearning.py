"""Stage 1 on mini-ImageNet pairs: flip-invariance unlearning (--task flip) or the non-flip control C2 (--task sameimg).

R1 trains the two-image input adapter and the new head. R2 loads the R1 model and also trains the chosen blocks.
"""
import argparse
import os

import pandas as pd
import tensorflow as tf

from data.pairs import batch_datagen, flip_generator, same_image_generator
from models import MODULES, get_backbone
from training_utils import make_callbacks, save_model, select_gpu

# Adam with the `decay` argument; newer TensorFlow versions keep it under `legacy`
Adam = getattr(tf.keras.optimizers, 'legacy', tf.keras.optimizers).Adam


def steps(n_images, batch_size):
    return -(-n_images // batch_size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--network_name', required=True, choices=list(MODULES))
    p.add_argument('--task', default='flip', choices=['flip', 'sameimg'])
    p.add_argument('--R', type=int, required=True, choices=[1, 2])
    p.add_argument('--unfreeze', help='R2 only: the blocks to train, see BLOCKS in the module of the backbone')
    p.add_argument('--checkpoint', help='R2: the R1 model (.h5). With --resume: the model to continue')
    p.add_argument('--resume', action='store_true', help='continue --checkpoint; the optimizer starts again')
    p.add_argument('--pairs_csv', required=True, help='list of images and labels, see data_preparation/')
    p.add_argument('--image_dir', default='', help='folder that the image paths in the CSV start from')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--batchsize', type=int, default=16)
    p.add_argument('--save_every', type=int, default=50, help='keep one checkpoint every N epochs')
    p.add_argument('--gpu', default='0')
    args = p.parse_args()
    if (args.R == 2 or args.resume) and not args.checkpoint:
        p.error('--checkpoint is needed for R2 and for --resume')

    select_gpu(args.gpu)
    backbone = get_backbone(args.network_name)
    if args.resume:
        model = backbone.load(args.checkpoint)
    elif args.R == 1:
        model = backbone.build_unlearning()
    else:
        model = backbone.unfreeze_unlearning(backbone.load(args.checkpoint), args.unfreeze)
    model.summary()
    print('Trainable weight tensors:', len(model.trainable_weights))

    pairs = pd.read_csv(args.pairs_csv, dtype=str)
    pairs['img_path'] = [os.path.join(args.image_dir, path) for path in pairs['img_path']]
    flows, n_steps = {}, {}
    for subset, seed in (('train', 32), ('val', 33)):
        df = pairs[pairs['subset'] == subset].reset_index(drop=True)
        main_flow, copy_flow = batch_datagen(df, backbone.IMAGE_SIZE, args.batchsize)
        flows[subset] = (flip_generator(main_flow, copy_flow) if args.task == 'flip'
                         else same_image_generator(main_flow, copy_flow, seed))
        n_steps[subset] = steps(len(df), args.batchsize)

    os.makedirs(args.out_dir, exist_ok=True)
    model.compile(optimizer=Adam(learning_rate=args.lr, decay=1e-4),
                  loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.2), metrics=['accuracy'])
    model.fit(flows['train'], steps_per_epoch=n_steps['train'], epochs=args.epochs,
              validation_data=flows['val'], validation_steps=n_steps['val'],
              callbacks=make_callbacks(args.out_dir, args.save_every))
    save_model(model, args.out_dir)


if __name__ == '__main__':
    main()
