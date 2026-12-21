"""Per-image predictions of a trained ultrasound model on a test set: the input of compare_models.py and roc_pr.py.

The test CSV comes from data_preparation/make_ultrasound_splits.py (columns Case, "Path Crop" and Sub_class_New).
Images are loaded as in training: resized to the input size of the model and scaled to [0, 1].
Output: one row per image with case, ground_truth, prediction (top-1 class) and the probabilities p_AB01 ... p_Normal.

Name the output files as compare_models.py expects them, for example
    python predict.py --model $SAVE_DIR/EffNetB5/original/seed1/R2/model.h5 --test_csv splits/test_lab.csv \
        --out predictions/laboratory/effnetb5_original_seed1.csv
    python predict.py --model $SAVE_DIR/ResNet152v2/unlearned_conv3-conv5/R2/model.h5 --test_csv splits/test_field.csv \
        --out predictions/field/resnet152v2_unlearned.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from stats import CLASSES


def load(path):
    for package in ('efficientnet.tfkeras', 'vit_keras.vit'):  # registers the custom layers of the saved models
        try:
            __import__(package)
        except ImportError:
            pass
    from tensorflow.keras.models import load_model
    return load_model(path, compile=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='model.h5 of a stage-2 run')
    ap.add_argument('--test_csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    from tensorflow.keras.preprocessing import image

    test = pd.read_csv(args.test_csv)
    model = load(args.model)
    size = model.input_shape[1]
    paths, probs = test['Path Crop'].tolist(), []
    for i in range(0, len(paths), args.batch_size):
        x = np.stack([image.img_to_array(image.load_img(p, target_size=(size, size))) for p in paths[i:i + args.batch_size]])
        probs.append(model.predict(x / 255., verbose=0))
        print(f'\r  {min(i + args.batch_size, len(paths))}/{len(paths)}', end='', flush=True)
    print()
    probs = np.concatenate(probs)

    out = pd.DataFrame({'case': test['Case'].values, 'ground_truth': test['Sub_class_New'].values,
                        'prediction': np.array(CLASSES)[probs.argmax(1)]})
    out = pd.concat([out, pd.DataFrame(probs, columns=[f'p_{c}' for c in CLASSES])], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f'accuracy {np.mean(out.prediction == out.ground_truth):.4f} on {len(out)} images -> {args.out}')


if __name__ == '__main__':
    main()
