"""Stage 2 on the ultrasound data: 15-class fine-tuning.

--init original starts from ImageNet weights; --init unlearned starts from the backbone of a stage-1 model.
R1 trains the new head. R2 loads the R1 model and also trains the chosen blocks. ViT-L/32 has R1 only.
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from data.ultrasound import data_generator
from models import MODULES, get_backbone
from training_utils import replace_prefix, make_callbacks, save_model, select_gpu

NUM_CLASSES = 15


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--network_name', required=True, choices=list(MODULES))
    p.add_argument('--init', required=True, choices=['original', 'unlearned'])
    p.add_argument('--R', type=int, required=True, choices=[1, 2])
    p.add_argument('--unfreeze', help='R2 only: the blocks to train, see BLOCKS in the module of the backbone')
    p.add_argument('--checkpoint', help='R1 of --init unlearned: the stage-1 model. R2: the R1 model. '
                                        'With --resume: the model to continue')
    p.add_argument('--resume', action='store_true', help='continue --checkpoint; the optimizer starts again')
    p.add_argument('--train_csv', required=True)
    p.add_argument('--val_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--batchsize', type=int, default=8)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--save_every', type=int, default=20, help='keep one checkpoint every N epochs')
    p.add_argument('--path_replace', default='', help='rewrite the image path prefix, "OLD=NEW"')
    p.add_argument('--gpu', default='0')
    args = p.parse_args()
    if (args.R == 2 or args.resume or args.init == 'unlearned') and not args.checkpoint:
        p.error('--checkpoint is needed for R2, for --resume and for --init unlearned')

    if args.seed is not None:
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)

    select_gpu(args.gpu)
    backbone = get_backbone(args.network_name)
    if args.resume:
        model = backbone.load(args.checkpoint)
    elif args.R == 2:
        model = backbone.unfreeze_downstream(backbone.load(args.checkpoint), args.init, args.unfreeze)
    elif args.init == 'original':
        model = backbone.build_original(NUM_CLASSES)
    else:
        model = backbone.build_unlearned(args.checkpoint, NUM_CLASSES)
    model.summary()
    print('Trainable weight tensors:', len(model.trainable_weights))

    train_df, val_df = (replace_prefix(pd.read_csv(f), 'Path Crop', args.path_replace)
                        for f in (args.train_csv, args.val_csv))
    train_flow, val_flow = data_generator(backbone.IMAGE_SIZE, args.batchsize, train_df, val_df, args.seed)
    print('Classes:', train_flow.class_indices)

    os.makedirs(args.out_dir, exist_ok=True)
    model.compile(optimizer=tf.keras.optimizers.RMSprop(learning_rate=args.lr), loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(train_flow, epochs=args.epochs, validation_data=val_flow,
              callbacks=make_callbacks(args.out_dir, args.save_every))
    save_model(model, args.out_dir)


if __name__ == '__main__':
    main()
