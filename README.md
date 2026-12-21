<div align="center">

# Mirror, mirror: Can pre-trained networks unlearn flip invariance?

**Code of the paper: data preparation, the unlearning steps, the training of every ultrasound model, and the evaluation**

![Python](https://img.shields.io/badge/Python-3.6%20%7C%203.9-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6%20%7C%202.10-FF6F00?logo=tensorflow&logoColor=white)
![Backbones](https://img.shields.io/badge/backbones-EfficientNet--B5%20%7C%20ResNet--152V2%20%7C%20ViT--L%2F32-257de0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25482492.svg)](https://doi.org/10.5281/zenodo.25482492)

[Idea](#the-idea) · [Contents](#contents) · [Quick start](#quick-start) · [Environments](#environments) · [Data](#data) · [Citation](#citation) · [License](#license)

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
| [`environments/`](environments) | two conda environments with the versions we used |
| [`data_preparation/`](data_preparation) | the mini-ImageNet pair list of the paper, and the scripts that make the pair list and the ultrasound splits |
| [`unlearning_steps/`](unlearning_steps/unlearning_steps.ipynb) | a notebook that shows the unlearning stage step by step, with its output |
| [`training/`](training) | the training code of the ultrasound models, one run script per model, with the settings of the paper |
| [`evaluation/`](evaluation) | predictions of the trained models, and the scripts behind the tables of the paper and of S1 Appendix: metrics, bootstrap intervals, McNemar tests, ROC and PR analysis, flip consistency, flip discrimination |

The models:

| Backbone | Original | Unlearned | C1, extended fine-tuning | C2, non-flip auxiliary task |
|:--|:-:|:-:|:-:|:-:|
| **EfficientNet-B5** | ✓ | ✓ | ✓ | ✓ |
| **ResNet-152V2** | ✓ | ✓ | | |
| **ViT-L/32** | ✓ | ✓ | | |

C1 and C2 are controls. C1 trains longer without unlearning. C2 replaces the flip task with another task on the same pairs.
EfficientNet-B5 is trained with seeds 1, 2 and 3; ResNet-152V2 and ViT-L/32 are single runs.

## Quick start

```bash
git clone https://github.com/Peckkie/Mirror-mirror-Can-pre-trained-networks-unlearn-flip-invariance-.git mirror-mirror
cd mirror-mirror
conda env create -f environments/cnn.yml        # Python, TensorFlow, CUDA and cuDNN
conda activate mirror-cnn
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib        # lets TensorFlow find CUDA
cd training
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
cd ../unlearning_steps && jupyter notebook unlearning_steps.ipynb
```

## Environments

| File | For | Python | TensorFlow |
|:--|:--|:-:|:-:|
| [`cnn.yml`](environments/cnn.yml) | EfficientNet-B5, ResNet-152V2, data preparation, evaluation, the notebook | 3.6.9 | 2.6.2 |
| [`vit.yml`](environments/vit.yml) | ViT-L/32 | 3.9.21 | 2.10.0 |

Both bring CUDA 11.2 and cuDNN 8.1 and need Linux with an NVIDIA GPU. We used the drivers 470 and 510. The Python packages are
listed in the `requirements` files next to the code. Set `LD_LIBRARY_PATH` as above each time you activate an environment.

## Data

| Data | Available |
|:--|:--|
| mini-ImageNet | public; the download page and the pair list are in [`data_preparation/`](data_preparation) |
| Ultrasound images | **not shared**, because they come from patients. The same holds for the image lists, the trained weights and the per-image predictions |

Stage 2 can be run on your own images. The two columns it needs are described in
[`data_preparation/README.md`](data_preparation/README.md#ultrasound).

## Citation

Please cite the paper; its reference will be added here when it is published. The code is archived on Zenodo:
[doi:10.5281/zenodo.25482492](https://doi.org/10.5281/zenodo.25482492) (all versions; each release also has its own DOI).
GitHub shows the reference of the code under "Cite this repository", from [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). mini-ImageNet and the ImageNet weights keep their own terms of use.
