"""Image pairs for the unlearning stage and for the non-flip control C2."""
import numpy as np
from PIL import ImageFile
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ImageFile.LOAD_TRUNCATED_IMAGES = True


def batch_datagen(df, image_size, batch_size):
    """Two augmented views of the same image list: the main image and its copy.

    Both flows use seed 32 and the same order, so the random draws of the two views are shared:
    the copy is moved in the same direction as the main image, with a wider range.
    """
    size = (image_size, image_size)
    main = ImageDataGenerator(rescale=1. / 255, rotation_range=30, width_shift_range=0.2, height_shift_range=0.2)
    copy = ImageDataGenerator(rescale=1. / 255, rotation_range=50, width_shift_range=0.5, height_shift_range=0.5)
    main_flow = main.flow_from_dataframe(dataframe=df, directory=None, x_col='img_path', y_col=None, target_size=size,
                                         batch_size=batch_size, color_mode='rgb', class_mode=None, seed=32, shuffle=False)
    copy_flow = copy.flow_from_dataframe(dataframe=df, directory=None, x_col='img_path', y_col='cls', target_size=size,
                                         batch_size=batch_size, color_mode='rgb', class_mode='binary', seed=32, shuffle=False)
    return main_flow, copy_flow


def flip_generator(main_flow, copy_flow):
    """Unlearning task. Label 1 (TRUE): the copy is not flipped. Label 0 (FALSE): the copy is flipped left to right."""
    while True:
        copy, label = next(copy_flow)
        main = next(main_flow)
        second = np.where(label.reshape(-1, 1, 1, 1) == 0.0, copy[:, :, ::-1, :], copy)
        yield [main, second], label


def same_image_generator(main_flow, copy_flow, seed):
    """Control C2, no flip. Label 1 (TRUE): the copy of the same image. Label 0 (FALSE): another image of the batch."""
    rng = np.random.default_rng(seed)
    previous = None
    while True:
        copy, label = next(copy_flow)
        main = next(main_flow)
        n = copy.shape[0]
        if n > 1:  # a non-zero shift never pairs an image with itself
            other = np.roll(copy, shift=int(rng.integers(1, n)), axis=0)
        else:
            other = previous[:1]
        second = np.where(label.reshape(-1, 1, 1, 1) == 0.0, other, copy)
        previous = copy
        yield [main, second], label
