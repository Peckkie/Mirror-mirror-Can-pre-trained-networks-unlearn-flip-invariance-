"""Face encoder: EfficientNet-B5 backbone, four dense layers, 128 values of length 1. Also reads the face images."""
from functools import lru_cache

import efficientnet.tfkeras as efn  # also registers the layers needed to load the unlearning model
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D, Input, Lambda
from tensorflow.keras.models import Model, load_model

IMAGE_SIZE = 300
TRAINED_LAYERS = 27  # only the last 27 layers of the backbone are trained, starting at block7b_se_squeeze


def build_backbone(init, checkpoint=None):
    """original: ImageNet weights. unlearned: backbone of the stage-1 model, or only its layers without a checkpoint."""
    shape = (IMAGE_SIZE, IMAGE_SIZE, 3)
    if init == 'original':
        return tf.keras.applications.EfficientNetB5(weights='imagenet', include_top=False, input_shape=shape)
    if checkpoint:
        return load_model(checkpoint, compile=False).get_layer('efficientnet-b5')
    return efn.EfficientNetB5(weights=None, include_top=False, input_shape=shape)


def build_encoder(init, checkpoint=None):
    backbone = build_backbone(init, checkpoint)
    # Set every layer: a stage-1 model keeps the frozen state it was saved with, also for layers among the last 27.
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= len(backbone.layers) - TRAINED_LAYERS
    image = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name='encoder_input')
    x = GlobalAveragePooling2D(name='encoder_pooling')(backbone(image))
    for units, dropout in ((1024, 0.3), (512, 0.2), (256, 0.05)):
        x = Dense(units, activation='relu')(x)
        x = Dropout(dropout)(x)
        x = BatchNormalization()(x)
    x = Dense(128)(x)
    x = Lambda(lambda v: tf.math.l2_normalize(v, axis=1), name='l2_normalize_embedding')(x)
    return Model(image, x, name='face_encoder')


@lru_cache(maxsize=None)
def read_image(path):
    image = tf.keras.preprocessing.image.load_img(path, target_size=(IMAGE_SIZE, IMAGE_SIZE), interpolation='bilinear')
    return np.asarray(image, dtype='uint8')


def read_batch(paths, pixels):
    """Values given to the network. scaled: -1 to 1. raw: 0 to 255."""
    batch = np.stack([read_image(str(p)) for p in paths]).astype('float32')
    return batch / 127.5 - 1 if pixels == 'scaled' else batch
