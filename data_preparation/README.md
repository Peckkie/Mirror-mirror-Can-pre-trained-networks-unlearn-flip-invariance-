<div align="center">

# Data Preparation

**Which images go into which set, and with which label**

[mini-ImageNet](#mini-imagenet) · [Ultrasound](#ultrasound)

</div>

---

| Data | Used for | In this repository |
|:--|:--|:--|
| **mini-ImageNet** | stage 1: unlearning, and the control C2 | the pair list of the paper and the script behind it; the images are public |
| **Ultrasound** | stage 2: fine-tuning and tests | the script only; **the images and their lists are not public** |

## mini-ImageNet

**1. Download the images.** We used the archives `train.tar`, `val.tar` and `test.tar` of
[this page](https://lyy.mpi-inf.mpg.de/mtl/download/) (84 × 84 pixels, 100 classes, 600 images per class). Unpack them into one
folder:

```
mini-imagenet/
├── train/<class>/<image>.jpg     64 classes
├── val/<class>/<image>.jpg       16 classes
└── test/<class>/<image>.jpg      20 classes
```

<details>
<summary>MD5 of the archives we used</summary>

| File | MD5 |
|:--|:--|
| `train.tar` | `62af9b3c839974dad2d474e6325795af` |
| `val.tar` | `ab02f050b0bf66823e7acb0c1ac1bc6b` |
| `test.tar` | `318185fc3e3bf8bc57de887d9682c666` |

</details>

**2. Use the pair list of the paper**, [`mini_imagenet_pairs.csv`](mini_imagenet_pairs.csv), one row per image:

| Column | Meaning |
|:--|:--|
| `img_path` | path inside the `mini-imagenet` folder |
| `cls` | `TRUE`: the second image of the pair is not flipped. `FALSE`: it is flipped left to right |
| `subset` | `train`, `val` or `test` of the unlearning stage |

| Subset | TRUE | FALSE | All |
|:--|--:|--:|--:|
| `train` | 21,000 | 21,000 | 42,000 |
| `val` | 6,000 | 6,000 | 12,000 |
| `test` | 3,000 | 3,000 | 6,000 |

The flip-discrimination accuracy in the paper (0.909 for EfficientNet-B5) is measured on the 6,000 pairs of `test`.

Keep the order of the rows, because training reads the images in this order. The folders `train`, `val` and `test` of the
download are the class split of mini-ImageNet. They are not the `subset` of this list: every subset holds images of all
100 classes.

The list has one row per image and not per pair. The two images of a pair are made from that image during training, by
[`training/data/pairs.py`](../training/data/pairs.py). [`unlearning_steps.ipynb`](../unlearning_steps/unlearning_steps.ipynb) shows
what they look like.

**To make a new list**, for other images or another split:

```bash
python make_pair_list.py --image_dir /path/to/mini-imagenet --out my_pairs.csv --seed 0
```

The script follows the rule of the paper, but it does not give back the list of the paper, because that list was drawn
without a fixed seed.

## Ultrasound

`make_ultrasound_splits.py` turns the image lists into the files that training and testing read:

```bash
python make_ultrasound_splits.py --lab_csv all_images.csv --field_csv field_images.csv --out_dir splits
```

| File | Rule | Images |
|:--|:--|--:|
| `train.csv` | laboratory data, folds 4 to 10 | 4,601 |
| `val.csv` | laboratory data, fold 3 | 656 |
| `test_lab.csv` | laboratory data, folds 1 and 2 | 1,312 |
| `test_field.csv` | field data, images with one of the 15 labels | 807 |

The script also counts the cases that two sets share. In our data this number is 0.

**To use your own images**, write a training and a validation CSV with these two columns:

| Column | Meaning |
|:--|:--|
| `Path Crop` | path of the image |
| `Sub_class_New` | one of the 15 classes: `AB01` to `AB07`, `AB081`, `AB082`, `AB083`, `AB09` to `AB12`, `Normal` |

The test CSVs need a third column, `Case`, the patient of each image: the confidence intervals of
[`evaluation/`](../evaluation) resample patients.

The ultrasound images are scaled, rotated, shifted, sheared, zoomed and changed in brightness during training, but never
flipped. See [`training/data/ultrasound.py`](../training/data/ultrasound.py).
