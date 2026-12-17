"""Parts shared by the two training scripts: GPU choice, checkpoints, logs and saving."""
import os
import time

import tensorflow as tf
from tensorflow.keras.callbacks import Callback, TensorBoard


def select_gpu(gpu):
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    print('Num GPUs:', len(tf.config.list_physical_devices('GPU')))


def replace_prefix(df, column, path_replace):
    """Rewrite the start of every image path, 'OLD=NEW', when the CSV was made on another machine."""
    if path_replace:
        old, new = path_replace.split('=', 1)
        df[column] = df[column].str.replace(old, new, n=1, regex=False)
    return df


class Checkpoints(Callback):
    """Keep the last model, and one every `every` epochs. Epoch numbers start at 0, so epoch50 is saved after 51 epochs."""

    def __init__(self, folder, every):
        super().__init__()
        self.folder, self.every = folder, every

    def on_epoch_end(self, epoch, logs=None):
        keep = epoch % self.every == 0 and epoch != 0
        self.model.save(os.path.join(self.folder, f'epoch{epoch}.h5' if keep else 'last.h5'))


def make_callbacks(out_dir, save_every):
    checkpoints = os.path.join(out_dir, 'checkpoints')
    logs = os.path.join(out_dir, 'tensorboard', time.strftime('run_%Y_%m_%d_%H_%M_%S'))
    os.makedirs(checkpoints, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    return [Checkpoints(checkpoints, save_every), TensorBoard(log_dir=logs, write_graph=False)]


def save_model(model, out_dir):
    """model.h5 (architecture and weights), model.json (architecture) and model.weights.h5 (weights)."""
    with open(os.path.join(out_dir, 'model.json'), 'w') as f:
        f.write(model.to_json())
    model.save_weights(os.path.join(out_dir, 'model.weights.h5'))
    model.save(os.path.join(out_dir, 'model.h5'))
    print('Saved:', os.path.join(out_dir, 'model.h5'))
