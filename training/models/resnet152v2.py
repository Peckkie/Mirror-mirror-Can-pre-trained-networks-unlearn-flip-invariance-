"""ResNet-152V2 (224 x 224), ImageNet weights of tf.keras.applications."""
import tensorflow as tf
from tensorflow.keras.layers import (BatchNormalization, Concatenate, Conv2D, Dense, Dropout, GlobalAveragePooling2D,
                                     Input)
from tensorflow.keras.models import Model, load_model

from models import set_trainable

IMAGE_SIZE = 224
BACKBONE = 'resnet152v2'  # layer that holds the backbone in the unlearning and unlearned models
BLOCKS = {
    'conv3': dict(prefixes=['conv3_block']),
    'conv3-conv5': dict(first='conv3_block'),
    'conv1-conv3': dict(prefixes=['conv1', 'conv2', 'conv3']),
}


def load(path):
    return load_model(path, compile=False)


def build_original(num_classes):
    """Downstream R1 without unlearning: ImageNet backbone, only the new head is trained."""
    backbone = tf.keras.applications.ResNet152V2(weights='imagenet', include_top=False,
                                                 input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = GlobalAveragePooling2D(name='head_pooling')(backbone.output)
    x = Dropout(0.5, name='head_dropout')(x)
    output = Dense(num_classes, activation='softmax', name='prediction_layer')(x)
    for layer in backbone.layers:
        layer.trainable = False
    return Model(backbone.input, output, name='ResNet152v2_USAI15AB')


def unfreeze_downstream(model, init, blocks):
    """Downstream R2: train the chosen blocks and the head."""
    head = model.get_layer('prediction_layer')
    layers = model.layers if init == 'original' else model.get_layer(BACKBONE).layers
    set_trainable(layers, **BLOCKS[blocks])
    head.trainable = True
    return model
