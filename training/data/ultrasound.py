"""Image generators for the 15-class ultrasound data. Horizontal flip is off."""
from PIL import ImageFile
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ImageFile.LOAD_TRUNCATED_IMAGES = True


def data_generator(image_size, batch_size, train_df, val_df, seed=None):
    train = ImageDataGenerator(rescale=1. / 255, rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
                               brightness_range=[0.5, 1.5], shear_range=0.4, zoom_range=0.2, horizontal_flip=False,
                               fill_mode='nearest')
    val = ImageDataGenerator(rescale=1. / 255)
    common = dict(directory=None, x_col='Path Crop', y_col='Sub_class_New', target_size=(image_size, image_size),
                  batch_size=batch_size, color_mode='rgb', class_mode='categorical')
    return (train.flow_from_dataframe(dataframe=train_df, seed=seed, **common),
            val.flow_from_dataframe(dataframe=val_df, **common))
