# Copy this file to config.sh and set your own paths. config.sh is ignored by git.

PYTHON=python3

# mini-ImageNet, laid out as {train,val,test}/<class>/<image>, and the pair list of the paper
MINI_IMAGENET_DIR=/path/to/mini-imagenet
PAIRS_CSV=../data_preparation/mini_imagenet_pairs.csv

# ultrasound split from data_preparation/make_ultrasound_splits.py: one row per image, columns "Path Crop" (image path) and "Sub_class_New" (one of the 15 classes)
USAI_TRAIN_CSV=/path/to/train.csv
USAI_VAL_CSV=/path/to/val.csv

# all models, checkpoints and logs are written here
SAVE_DIR=/path/to/outputs
