<div align="center">

# Training Code

**Every ultrasound model of the paper, one run script per model**

![Python](https://img.shields.io/badge/Python-3.6%20%7C%203.9-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6%20%7C%202.10-FF6F00?logo=tensorflow&logoColor=white)

[Models](#models) · [Quick start](#quick-start) · [Settings](#settings) · [Files](#files) · [Notes](#notes)

</div>

---

## Models

```mermaid
flowchart LR
    I["ImageNet<br/>backbone"] --> O["Original<br/>R1 200, R2 200 epochs"]
    I --> C1["C1 extended<br/>R1 200, R2 600 epochs"]
    I --> S["Stage 1: flip task<br/>mini-ImageNet pairs"] --> U["Unlearned<br/>R1 200, R2 200 epochs"]
    I --> T["Stage 1: same image?<br/>no flip"] --> C2["C2 non-flip<br/>R1 200, R2 200 epochs"]
    U ~~~ Z[" "]
    style Z fill:none,stroke:none
```

| Backbone | Model | Stage 1, mini-ImageNet | Stage 2, ultrasound | Runs |
|:--|:--|:--|:--|:-:|
| **EfficientNet-B5** | Original | none | `effnetb5_original.sh` | 3 seeds |
| | Unlearned | `effnetb5_unlearning_stage.sh` | `effnetb5_unlearned.sh` | 3 seeds |
| | C1, extended fine-tuning | none | `effnetb5_C1_extended.sh` | 3 seeds |
| | C2, non-flip auxiliary task | `effnetb5_C2_stage1.sh` | `effnetb5_C2_nonflip.sh` | 3 seeds |
| **ResNet-152V2** | Original | none | `resnet152v2_original.sh` | 1 |
| | Unlearned | `resnet152v2_unlearning_stage.sh` | `resnet152v2_unlearned.sh` | 1 |
| **ViT-L/32** | Original | none | `vitl32_original.sh` | 1 |
| | Unlearned | `vitl32_unlearning_stage.sh` | `vitl32_unlearned.sh` | 1 |

In R1 only the new layers are trained. In R2 the chosen blocks are trained as well. ViT-L/32 trains every layer from the start
and has no R2.

The code uses shorter names than the paper:

| Code | Paper |
|:--|:--|
| stage 1, stage 2 | unlearning stage, downstream stage |
| R1, R2 | first step with the backbone frozen, second step with blocks unfrozen |
| `B4-B7`, `B4`, `B1-B4` | block4 to block7, block4, block1 to block4 |
| `B5a-B7` | block5a_se_excite to block7 |
| `conv3-conv5`, `conv3`, `conv1-conv3` | conv3 to conv5, conv3, conv1 to conv3 |

## Quick start

**1. Install.** The CNNs and the ViT need different TensorFlow versions, so use two environments.

```bash
conda env create -f environments/cnn.yml    # EfficientNet-B5 and ResNet-152V2
conda env create -f environments/vit.yml    # ViT-L/32
conda activate mirror-cnn                   # or mirror-vit
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib    # lets TensorFlow find CUDA
cd training
```

Without conda, install `requirements-cnn.txt` or `requirements-vit.txt` with pip, and CUDA 11.2 and cuDNN 8.1 yourself.

**2. Set your paths.**

```bash
cp config.example.sh config.sh
```

**3. Prepare the data** as described in [`data_preparation/`](../data_preparation). The pair list of the paper is already set in
`config.example.sh`.

**4. Train.** For example, the unlearned EfficientNet-B5 with seed 1 on GPU 0:

```bash
bash scripts/effnetb5_unlearning_stage.sh 0
bash scripts/effnetb5_unlearned.sh 1 0
```

A model that is already finished is skipped, so a script can be started again after a stop.

| To do this | Add in front of the command |
|:--|:--|
| Quick test with one epoch | `E_R1=1 E_R2=1` |
| Fit a smaller GPU | `EXTRA_ARGS="--batchsize 4"` |

## Settings

These are the values the models of the paper were trained with.

**Stage 1**, Adam with decay 10<sup>−4</sup>, binary cross-entropy with label smoothing 0.2:

| Backbone | Input | R1: epochs, rate, batch | R2: epochs, rate, batch | Blocks trained in R2 |
|:--|:-:|:-:|:-:|:--|
| EfficientNet-B5 | 456 | 200, 1e-5, 16 | 51, 1e-6, 16 | `B4-B7` |
| EfficientNet-B5, C2 | 456 | 200, 1e-5, 16 | 50, 1e-6, 16 | `B4-B7` |
| ResNet-152V2 | 224 | 200, 2e-5, 32 | 200, 1e-5, 16 | `conv3-conv5` |
| ViT-L/32 | 384 | 200, 1e-5, 32 | no R2 | all layers |

The 51 epochs of EfficientNet-B5 are the checkpoint at epoch 50 in the paper: the file called epoch 50 was saved after 51 epochs.

Both images of a pair are rotated and shifted: the main image by up to 30° and 20% of its size, its copy by up to 50° and 50%.
The two share their random numbers, so the copy moves in the same direction, only further.

**Stage 2**, RMSprop with a constant rate, categorical cross-entropy:

| Model | R1: epochs, rate, batch | R2: epochs, rate, batch | Blocks trained in R2 |
|:--|:-:|:-:|:--|
| EfficientNet-B5 Original, C2 | 200, 2e-5, 8 | 200, 1e-5, 8 | `B5a-B7` |
| EfficientNet-B5 Unlearned, seeds 2 and 3 | 200, 2e-5, 8 | 200, 1e-5, 8 | `B5a-B7` |
| EfficientNet-B5 Unlearned, seed 1 | 200, 2e-5, 16 | 200, **2e-5**, **16** | `B5a-B7` |
| EfficientNet-B5 C1 | 200, 2e-5, 8 | 600, 1e-5, 8 | `B5a-B7` |
| ResNet-152V2 Original | 200, 2e-5, 32 | 200, 2e-5, 16 | `conv3-conv5` |
| ResNet-152V2 Unlearned | 200, 2e-5, 16 | 200, 2e-5, 16 | `conv3-conv5` |
| ViT-L/32 Original | 200, 2e-5, 8 | no R2 | all layers |
| ViT-L/32 Unlearned | 200, 2e-5, 32 | no R2 | all layers |

The images are scaled to 0 to 1, and changed at random: rotation up to 30°, shifts up to 20%, brightness 0.5 to 1.5, shear 0.4,
zoom up to 20%. They are never flipped.

**Seed 1 of the unlearned EfficientNet-B5 is an earlier run** with a higher rate and a larger batch than seeds 2 and 3. The run
script uses the values of seeds 2 and 3. To train with the values of seed 1:

```bash
EXTRA_ARGS="--batchsize 16 --lr 2e-5" bash scripts/effnetb5_unlearned.sh 1 0
```

The R2 values come from its model file and training log. Its R1 model was not kept, so the R1 values are those of the other
runs of the same series.

<details>
<summary><b>Comparison of the blocks unfrozen in stage 1</b></summary>

<br/>

Pass the blocks as the last argument, for both stages:

```bash
bash scripts/effnetb5_unlearning_stage.sh 0 B1-B4
bash scripts/effnetb5_unlearned.sh 1 0 B1-B4
```

| Backbone | Blocks | Epochs in R2 of stage 1 |
|:--|:--|:-:|
| EfficientNet-B5 | `B4-B7` (used in the paper) | 51 |
| | `B4` | 141 |
| | `B1-B4` | 108 |
| | `B5a-B7` | 200 |
| ResNet-152V2 | `conv3-conv5` (used in the paper), `conv3`, `conv1-conv3` | 200 |

</details>

## Files

| File | Role |
|:--|:--|
| `scripts/` | one run script per model, with its settings |
| `train_unlearning.py` | stage 1: the flip task, or the same-image task of C2 |
| `train_downstream.py` | stage 2: 15-class fine-tuning |
| `models/` | one module per backbone: how each model is built and which blocks are trained |
| `data/pairs.py` | image pairs and labels of stage 1 |
| `data/ultrasound.py` | image generators of stage 2 |
| `training_utils.py` | checkpoints, logs, saving |

Each run writes `model.h5`, `model.json`, `model.weights.h5`, `checkpoints/` and `tensorboard/`.

## Notes

- **This is a tidied version of the lab code.** Both versions were built side by side: the layers, the trainable layers and the
  training batches are the same.
- **Long runs were stopped and continued** with `--resume`. The optimizer, and with it the learning-rate decay, starts again at
  each resume, so one uninterrupted run is close to the original training but not equal to it.
- **ViT-L/32 Unlearned** was rebuilt from the architecture stored in the trained model file, because its script was not kept.
  Its classification head is not the same as the head of ViT-L/32 Original.
- **The face-matching experiment** is in [`face_matching/`](../face_matching).
- **The ultrasound images and the trained weights are not included**, because they come from patient data.
