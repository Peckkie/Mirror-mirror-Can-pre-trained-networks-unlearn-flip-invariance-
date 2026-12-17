"""Backbones. A module is imported only when it is asked for, so each one needs only its own packages."""
import importlib

MODULES = {
    'EffNetB5': 'models.efficientnet_b5',
    'ResNet152v2': 'models.resnet152v2',
    'ViTL32': 'models.vit_l32',
}


def get_backbone(name):
    return importlib.import_module(MODULES[name])


def set_trainable(layers, prefixes=(), first=None):
    """Train the layers whose name starts with one of `prefixes`, or every layer from `first` on. Freeze the rest."""
    reached = False
    for layer in layers:
        reached = reached or (first is not None and layer.name.startswith(first))
        layer.trainable = reached or layer.name.startswith(tuple(prefixes))
