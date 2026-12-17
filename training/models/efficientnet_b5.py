"""EfficientNet-B5 (456 x 456), ImageNet weights of the `efficientnet` package.

The generators scale images to [0, 1]. tf.keras.applications.EfficientNetB5 must not be used here: it rescales the
input again inside the model.
"""
import efficientnet.tfkeras as efn
from tensorflow.keras.layers import (BatchNormalization, Concatenate, Conv2D, Dense, Dropout, GlobalAveragePooling2D,
                                     Input)
from tensorflow.keras.models import Model, load_model

from models import set_trainable

IMAGE_SIZE = 456
BACKBONE = 'efficientnet-b5'  # layer that holds the backbone in the unlearning and unlearned models
BLOCKS = {
    'B4': dict(prefixes=['block4']),
    'B4-B7': dict(prefixes=['block4', 'block5', 'block6', 'block7']),
    'B1-B4': dict(prefixes=['block1', 'block2', 'block3', 'block4']),
    'B5a-B7': dict(first='block5a_se_excite'),
}


def load(path):
    return load_model(path, compile=False)


def build_original(num_classes):
    """Downstream R1 without unlearning: ImageNet backbone, only the new head is trained."""
    backbone = efn.EfficientNetB5(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = GlobalAveragePooling2D(name='head_pooling')(backbone.output)
    x = Dropout(0.5, name='head_dropout')(x)
    output = Dense(num_classes, activation='softmax', name='prediction_layer')(x)
    for layer in backbone.layers:
        layer.trainable = False
    return Model(backbone.input, output)


def unfreeze_downstream(model, init, blocks):
    """Downstream R2: train the chosen blocks and the head."""
    head = model.get_layer('prediction_layer')
    layers = model.layers if init == 'original' else model.get_layer(BACKBONE).layers
    set_trainable(layers, **BLOCKS[blocks])
    head.trainable = True
    return model


def build_unlearning():
    """Unlearning R1: two images -> 6 channels -> 1x1 convolution -> frozen backbone -> one sigmoid unit."""
    first = Input((IMAGE_SIZE, IMAGE_SIZE, 3))
    second = Input((IMAGE_SIZE, IMAGE_SIZE, 3))
    x = Concatenate(axis=-1)([first, second])
    x = Conv2D(3, (1, 1), activation='relu')(x)
    x = BatchNormalization()(x)
    backbone = efn.EfficientNetB5(weights='imagenet', include_top=False)
    for layer in backbone.layers:
        layer.trainable = False
    x = GlobalAveragePooling2D(name='head_pooling')(backbone(x))
    x = Dropout(0.5, name='head_dropout')(x)
    output = Dense(1, activation='sigmoid', name='prediction_layer')(x)
    return Model([first, second], output)


def unfreeze_unlearning(model, blocks):
    """Unlearning R2: train the chosen blocks, the input adapter and the head."""
    set_trainable(model.get_layer(BACKBONE).layers, **BLOCKS[blocks])
    return model


def build_unlearned(checkpoint, num_classes):
    """Downstream R1 after unlearning: keep the backbone of the stage-1 model, drop its adapter and its head."""
    backbone = load(checkpoint).get_layer(BACKBONE)
    for layer in backbone.layers:
        layer.trainable = False
    image = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name='new_input')
    x = GlobalAveragePooling2D()(backbone(image))
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax', name='prediction_layer')(x)
    return Model(image, output)
