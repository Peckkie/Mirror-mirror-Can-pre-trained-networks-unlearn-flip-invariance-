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


def build_unlearning():
    """Unlearning stage: two images -> 6 channels -> 1x1 convolution -> backbone -> one sigmoid unit."""
    first = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name='input1')
    second = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name='input2')
    x = Concatenate(axis=-1)([first, second])
    x = Conv2D(3, kernel_size=1, activation='gelu', name='reduce_channels')(x)
    x = BatchNormalization(name='batch_norm')(x)
    x = Flatten()(_backbone()(x))
    x = BatchNormalization(name='BatchNormalization_1')(x)
    x = Dense(256, activation='relu', name='Dense256')(x)
    x = BatchNormalization(name='BatchNormalization_2')(x)
    output = Dense(1, activation='sigmoid', name='pred_layer')(x)
    return Model([first, second], output, name='Vit_Unlearn')


def build_unlearned(checkpoint, num_classes):
    """Downstream after unlearning: keep the backbone of the stage-1 model, drop its adapter and its head.

    The script that built this model was not kept. This function follows the architecture stored in the trained model
    file. Its head is not the same as the head of build_original.
    """
    backbone = load(checkpoint).get_layer(BACKBONE)
    image = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name='new_input')
    x = Flatten()(backbone(image))
    x = Dense(1024, activation='relu')(x)
    x = BatchNormalization()(x)
    output = Dense(num_classes, activation='softmax', name='prediction_layer')(x)
    return Model(image, output, name='vitl-32_USAI')
