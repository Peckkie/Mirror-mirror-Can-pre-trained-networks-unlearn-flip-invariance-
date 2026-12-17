"""ViT-L/32 (384 x 384), ImageNet-21k + ImageNet-2012 weights of `vit_keras`. Every layer is trained from the start."""
from tensorflow.keras.layers import BatchNormalization, Concatenate, Conv2D, Dense, Flatten, Input
from tensorflow.keras.models import Model, load_model
from vit_keras import vit

IMAGE_SIZE = 384
BACKBONE = 'vit-l32'  # layer that holds the backbone in the unlearning and unlearned models
BLOCKS = {}           # one configuration only: there is no R2


def load(path):
    return load_model(path, compile=False)


def _backbone():
    return vit.vit_l32(image_size=IMAGE_SIZE, pretrained=True, include_top=False, pretrained_top=False)


def build_original(num_classes):
    """Downstream without unlearning."""
    backbone = _backbone()
    x = Flatten()(backbone.output)
    x = BatchNormalization(name='BatchNormalization_1')(x)
    x = Dense(256, activation='gelu', name='Dens256')(x)
    x = BatchNormalization(name='BatchNormalization_2')(x)
    output = Dense(num_classes, activation='softmax', name='Pred_15AB')(x)
    return Model(backbone.input, output, name='ViT_USAI')
