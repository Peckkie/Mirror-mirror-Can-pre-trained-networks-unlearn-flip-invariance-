<div align="center">

# Mirror, mirror: Can pre-trained networks unlearn flip invariance?

**Code of the paper: data preparation, the unlearning steps, the training of every ultrasound model, and face matching**

![Python](https://img.shields.io/badge/Python-3.6%20%7C%203.9-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6%20%7C%202.10-FF6F00?logo=tensorflow&logoColor=white)
![Backbones](https://img.shields.io/badge/backbones-EfficientNet--B5%20%7C%20ResNet--152V2%20%7C%20ViT--L%2F32-257de0)

[Idea](#the-idea) · [Contents](#contents) · [Quick start](#quick-start) · [Data](#data) · [Citation](#citation)

</div>

---

## The idea

Networks trained on ImageNet treat an image and its mirror image as the same thing. In ultrasound, left and right carry
meaning. We therefore add one stage before fine-tuning: the network sees two versions of an image and has to say whether the
second one was flipped.

<div align="center">
<img src="unlearning_steps/pairs.png" width="760" alt="Four image pairs. In the two TRUE pairs the second image is not flipped, in the two FALSE pairs it is flipped left to right."/>
<br/>
<sub>Training pairs of the unlearning stage, made from four demo images.</sub>
</div>

<br/>

```mermaid
flowchart LR
    A["ImageNet<br/>weights"] --> B["Stage 1: unlearning<br/>flipped or not?<br/>mini-ImageNet pairs"]
    B --> C["Stage 2: fine-tuning<br/>15 ultrasound classes"]
    style B fill:#257de0,color:#ffffff,stroke:#257de0
```

## Contents

| Folder | What is inside |
|:--|:--|
| [`data_preparation/`](data_preparation) | the mini-ImageNet pair list of the paper, and the scripts that make the pair list and the ultrasound splits |
| [`unlearning_steps/`](unlearning_steps/unlearning_steps.ipynb) | a notebook that shows the unlearning stage step by step, with its output |
| [`training/`](training) | the training code of the ultrasound models, one run script per model, with the settings of the paper |
| [`face_matching/`](face_matching) | the face-matching experiment: the list of CelebA identities, training with triplet loss, and the test metrics |

The models:

| Backbone | Original | Unlearned | C1, extended fine-tuning | C2, non-flip auxiliary task |
|:--|:-:|:-:|:-:|:-:|
| **EfficientNet-B5** | ✓ | ✓ | ✓ | ✓ |
| **ResNet-152V2** | ✓ | ✓ | | |
| **ViT-L/32** | ✓ | ✓ | | |

C1 and C2 are controls. C1 trains longer without unlearning. C2 replaces the flip task with another task on the same pairs.
Face matching compares Original, called baseline in the paper, and Unlearned, both with EfficientNet-B5.

## Quick start

```bash
git clone https://github.com/Peckkie/Mirror-mirror-Can-pre-trained-networks-unlearn-flip-invariance-.git mirror-mirror
cd mirror-mirror/training
pip install -r requirements-cnn.txt             # ViT-L/32 needs requirements-vit.txt in a second environment
cp config.example.sh config.sh                  # then set your own paths in config.sh
```

Train the unlearned EfficientNet-B5 on GPU 0:

```bash
bash scripts/effnetb5_unlearning_stage.sh 0     # stage 1: unlearning on mini-ImageNet
bash scripts/effnetb5_unlearned.sh 1 0          # stage 2: fine-tuning, seed 1
```

The other models work the same way. See [`training/README.md`](training/README.md).

To follow the unlearning stage on four demo images, no dataset is needed:

```bash
pip install jupyter matplotlib
cd ../unlearning_steps && jupyter notebook unlearning_steps.ipynb
```

## Data

| Data | Available |
|:--|:--|
| mini-ImageNet | public; the download page and the pair list are in [`data_preparation/`](data_preparation) |
| CelebA | public, for non-commercial research; the identities we used are in [`face_matching/celeba_identities.csv`](face_matching/celeba_identities.csv) |
| Ultrasound images | **not shared**, because they come from patients. The same holds for the image lists and the trained weights |

Stage 2 can be run on your own images. The two columns it needs are described in
[`data_preparation/README.md`](data_preparation/README.md#ultrasound).

## Citation

The paper is not published yet. The reference will be added here.
