<div align="center">

# Face Matching

**Does a network that unlearned flip invariance separate identities better?**

![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?logo=tensorflow&logoColor=white)

[Data](#data) · [Quick start](#quick-start) · [Settings](#settings) · [Notes](#notes)

</div>

---

Two face encoders are trained with the same triplet loss. They differ in where they start: **Original**, called baseline in the
paper, starts from ImageNet weights. **Unlearned** starts from the network of the unlearning stage.

```mermaid
flowchart LR
    I["ImageNet<br/>EfficientNet-B5"] --> O["Original<br/>triplet loss"]
    U["Unlearned<br/>EfficientNet-B5"] --> N["Unlearned<br/>triplet loss"]
    O --> D["distances of<br/>84,147 test pairs"]
    N --> D
    D --> M["ROC-AUC, EER,<br/>TAR at FAR"]
    style U fill:#257de0,color:#ffffff,stroke:#257de0
```

## Data

The faces are 110 identities of [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).
[`celeba_identities.csv`](celeba_identities.csv) lists them, with the identity numbers of `identity_CelebA.txt`:

| `subset` | Identities | Images | Used for |
|:--|--:|--:|:--|
| `train` | 72 | 1,864 | 6,480 triplets |
| `val` | 8 | 222 | 48 triplets |
| `test1`, `test2`, `test3` | 10 + 10 + 10 | 237 + 234 + 241 | 8,339 same-person pairs, 75,808 different-person pairs |

- **All images** of these identities are used, except `174980.jpg`.
- **Faces** are cropped to the bounding box that comes with CelebA.
- **Triplets:** every ordered pair of the first 10 images of an identity (3 in `val`), each with one random image of another
  identity.
- **Test pairs:** every pair of two images inside one test set. No test identity is used in training.

The images are not in this repository. CelebA is for non-commercial research only and does not allow copies, so please download
it from its own page.

## Quick start

**1. Install.**

```bash
conda env create -f environments/face.yml
conda activate mirror-face
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib    # lets TensorFlow find CUDA
cd face_matching
```

**2. Prepare the faces.** The CelebA folder needs `img_celeba/` (the in-the-wild images) and `Anno/`.

```bash
python prepare_faces.py --celeba_dir /path/to/CelebA --out_dir faces
```

**3. Train both encoders.** Unlearned needs the stage-1 model with the blocks `B5a-B7`, from
`bash scripts/effnetb5_unlearning_stage.sh 0 B5a-B7` in [`training/`](../training).

```bash
python train_triplet.py --faces_dir faces --init original --out_dir outputs/original
python train_triplet.py --faces_dir faces --init unlearned --out_dir outputs/unlearned \
    --checkpoint /path/to/outputs/EffNetB5/unlearning_stage/R2_B5a-B7/model.h5
```

**4. Compare them on the test pairs.**

```bash
python compute_distances.py --faces_dir faces --init original \
    --weights outputs/original/encoder.weights.h5 --out_csv outputs/original/distances.csv
python compute_distances.py --faces_dir faces --init unlearned \
    --weights outputs/unlearned/encoder.weights.h5 --out_csv outputs/unlearned/distances.csv
python evaluate.py --original outputs/original/distances.csv --unlearned outputs/unlearned/distances.csv
```

## Settings

These are the values the two encoders of the paper were trained with, one run each.

| Setting | Value |
|:--|:--|
| Input | 300 × 300 |
| Layers after the backbone | average pooling, dense 1024, 512 and 256, then 128 values scaled to length 1 |
| Trained layers | the last 27 layers of the backbone and all new layers |
| Loss | triplet loss on squared distances, margin 1.0 |
| Optimizer | Adam, rate 10<sup>−4</sup>, cosine decay with restarts (first after 1,000 steps, then twice as long each time) |
| Length | 200 epochs, batch 8 |
| Model used for the test | after the last epoch |

What is not the same for the two encoders:

| | Original | Unlearned |
|:--|:--|:--|
| Backbone | `tf.keras.applications`, ImageNet weights | `efficientnet` package, blocks `B5a-B7` unlearned |
| Pixel values in training | −1 to 1 | −1 to 1 |
| Pixel values in the test | 0 to 255 | −1 to 1 |

The backbone of Original scales its input itself and expects 0 to 255. To use that range in training as well, add
`--pixels raw`.

## Notes

- **This is a tidied version of the lab code.** With the weights of the paper it gives the same distances: all 84,147 differ by
  less than 0.004 from the stored ones, and every metric is the same to three decimals.
- **The triplets are drawn at random.** The lab code had no fixed seed, so `prepare_faces.py` gives other triplets than the ones
  of the paper, made by the same rule.
- **The `train` and `val` identities are those of Original.** Unlearned was trained on the same 80 identities with another random
  split, which was not kept.
- **Origin.** The lab code was based on the notebook
  [Face identification with few-shot learning and triplet loss](https://github.com/MorrisOh/Face-identification-with-Few-Shot-Learning-and-triplet-loss)
  by MorrisOh.
