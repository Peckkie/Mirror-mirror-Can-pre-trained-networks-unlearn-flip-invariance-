<div align="center">

# Evaluation

**From the trained models to the tables of the paper**

[Steps](#steps) · [Tables](#tables) · [Prediction files](#prediction-files) · [Statistics](#statistics)

</div>

---

## Steps

`predict.py`, `flip_consistency.py` and `flip_discrimination.py` run the models: use the environment of the CNNs
(`mirror-cnn`), or `mirror-vit` for ViT-L/32. The statistics need no GPU and run in Python 3.9 or later with
[`requirements.txt`](requirements.txt), the versions we checked the tables with.

**1. Predict** each test set with each trained model. The test sets come from
[`data_preparation/make_ultrasound_splits.py`](../data_preparation/make_ultrasound_splits.py).

```bash
cd evaluation
python predict.py --model $SAVE_DIR/EffNetB5/original/seed1/R2/model.h5 \
    --test_csv splits/test_lab.csv --out predictions/laboratory/effnetb5_original_seed1.csv
```

Repeat for the field set and for every model, with the file names listed [below](#prediction-files).

**2. Compute the tables.**

```bash
python compare_models.py --pred_dir predictions --out results     # Tables 3, 4, 5, 7 and F
python roc_pr.py --pred_dir predictions --out results/roc_pr      # Tables C, D and E
```

**3. Flip consistency** (Table 8), forward passes only, once per test set:

```bash
python flip_consistency.py --test_csv splits/test_lab.csv --save_dir $SAVE_DIR --out results/flip_consistency_lab
python flip_consistency.py --test_csv splits/test_field.csv --save_dir $SAVE_DIR --out results/flip_consistency_field
```

**4. Flip discrimination** on the 6,000 held-out test pairs of mini-ImageNet, the check that stage 1 learned its task:

```bash
python flip_discrimination.py --model $SAVE_DIR/EffNetB5/unlearning_stage/R2_B4-B7/model.h5 \
    --pairs_csv ../data_preparation/mini_imagenet_pairs.csv --image_dir /path/to/mini-imagenet --out results/flip_pairs_effnetb5.csv
```

## Tables

| Paper | Script | Output |
|:--|:--|:--|
| Tables 2 and 6, single runs | `compare_models.py` | `per_run.csv` |
| Table 3 | `compare_models.py` | `effnetb5_summary.csv` |
| Tables 4 and 7 | `compare_models.py` | `effnetb5_differences.csv`, `mcnemar.csv` |
| Table 5 | `compare_models.py` | `single_run_differences.csv`, `mcnemar.csv` |
| Table 8 | `flip_consistency.py` | `summary.csv`, `differences.csv` |
| S1 Appendix, Tables C and D | `roc_pr.py` | `effnetb5_summary.csv`, `effnetb5_differences.csv` |
| S1 Appendix, Table E | `roc_pr.py` | `single_runs.csv` |
| S1 Appendix, Table F | `compare_models.py` | `per_run.csv` |
| Flip-discrimination accuracy | `flip_discrimination.py` | printed, and one row per pair |

## Prediction files

One folder per test set, `laboratory/` and `field/`, with the same file names in both:

| Model | File |
|:--|:--|
| EfficientNet-B5, seeds 1 to 3 | `effnetb5_original_seed1.csv` … `effnetb5_unlearned_seed1.csv` … `effnetb5_C1_seed1.csv` … `effnetb5_C2_seed3.csv` |
| ResNet-152V2 | `resnet152v2_original.csv`, `resnet152v2_unlearned.csv` |
| ViT-L/32 | `vitl32_original.csv`, `vitl32_unlearned.csv` |

Each file has one row per image, in the order of the test CSV: `case`, `ground_truth`, `prediction` and the 15 probabilities
`p_AB01` … `p_Normal`. All files of a test set must list the same images in the same order.

**Our prediction files are not shared**, because they describe the images of patients.

## Statistics

- **Metrics.** Precision, recall and F1 are macro-averaged over the classes that occur in the ground truth or in the
  predictions. Balanced accuracy is the mean recall over the classes in the ground truth. Sensitivity and specificity
  refer to the Normal versus Abnormal decision; an image is called abnormal when its top-1 class is not Normal.
- **ROC and PR.** The score is the log-odds of Abnormal, log(sum of the 14 abnormal probabilities) − log P(Normal).
  PR-AUC is the average precision.
- **Confidence intervals.** Case-level bootstrap: 2,000 resamples of patients, the same resamples for all models of a
  test set, 95% percentile interval. For EfficientNet-B5 the difference is averaged over the three seed pairs within each
  resample. A difference is called significant when its interval does not contain zero.
- **McNemar.** Exact test on per-image correctness: a two-sided binomial test of the images that only one of the two
  models classifies correctly.
- **Random numbers.** Seed 2026. EfficientNet-B5 draws the laboratory set first and then the field set from one generator,
  so a missing test set changes the intervals of the other. Run on our prediction files, these scripts reproduce the values
  of Tables 3, 4, 7, 8, C, D, E and F.
