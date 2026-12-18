# Breast Ultrasound Cancer Classification

### *Classical Machine Learning vs Deep Learning on the BUSI Dataset*

**Project report · Machine Learning course (Year 4, Term 1) · CADT, Institute of Digital Technology**

*December 2026*

> This is a course project, not a diagnostic tool. None of the models here should be used on patients.

---

## Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Research questions](#3-research-questions)
4. [Dataset and exploratory data analysis](#4-dataset-and-exploratory-data-analysis)
5. [Data quality: near-duplicate images](#5-data-quality-near-duplicate-images)
6. [Methods](#6-methods)
7. [Evaluation design](#7-evaluation-design)
8. [Implementation and reproducibility](#8-implementation-and-reproducibility)
9. [Results](#9-results)
10. [Discussion](#10-discussion)
11. [Limitations and threats to validity](#11-limitations-and-threats-to-validity)
12. [Future work](#12-future-work)
13. [Conclusions](#13-conclusions)
14. [References](#14-references)
15. [Appendices](#appendices)

---

## 1. Abstract

We classify breast ultrasound images from the public BUSI dataset (780 images, 600 patients) into three classes:
**normal**, **benign** and **malignant**. We compare eight classical machine-learning models (logistic regression,
k-nearest neighbours, linear and RBF support vector machines, decision tree, random forest, gradient boosting and a
multilayer perceptron) trained on two feature sets: 39 hand-crafted intensity and texture features, and 512 features
from a frozen ImageNet ResNet18. A third, deliberately weak feature set (the original image size) serves as a
shortcut check. We also fine-tune ResNet18 end to end on the images. Every system is scored on the **same 15 outer
folds** (5-fold stratified cross-validation repeated 3 times), with hyperparameters chosen by an inner grid search
(nested cross-validation).

We found that **41% of BUSI images (320 of 780) have a near-duplicate** in the dataset, and **10 duplicate pairs carry
conflicting labels**. Splitting the data without accounting for this inflated a 1-nearest-neighbour classifier by
0.08 macro-F1, which is more than the gap between most of the models we compare. All results use folds that keep
duplicates together.

The fine-tuned CNN is the best single system (**macro-F1 0.783 ± 0.051, macro-AUC 0.931, malignant recall 0.84**),
but it is **not significantly better** than an RBF SVM on frozen ResNet18 features (0.744 ± 0.045; Nadeau–Bengio
corrected t-test, p = 0.27). The choice of **representation matters far more than the choice of algorithm**: frozen
deep features beat hand-crafted features by 0.17 macro-F1 (p < 0.001), while six of eight models on deep features fall
within 0.72–0.74. 32–64 PCA components carry as much information as all 512 features. Learning curves show
high-variance, data-limited models. k-means does not recover the classes (ARI ≈ 0). Grad-CAM shows that correct CNN
predictions mostly focus on the lesion, while many errors focus elsewhere, including on burned-in scanner text.

---

## 2. Introduction

### 2.1 Motivation

Breast cancer is the most commonly diagnosed cancer in women worldwide. Ultrasound is a cheap, radiation-free,
widely available imaging method and is often used alongside or instead of mammography, especially for dense breast
tissue. Ultrasound images are, however, noisy (speckle), operator-dependent and hard to read, which makes automatic
classification attractive and difficult at the same time.

### 2.2 The problem with small medical datasets

Public medical image datasets are **small** and **imbalanced**. With a few hundred images, many common shortcuts
produce scores that do not hold up:

- a single lucky train/test split;
- choosing hyperparameters on the test set;
- fitting a scaler or PCA on all data before splitting;
- the same scan appearing on both sides of the split;
- reporting accuracy on imbalanced classes;
- declaring one model "better" from a difference smaller than the fold-to-fold noise.

The aim of this project is therefore twofold: to find which model family classifies breast ultrasound best, and to
do so **under an evaluation we can trust**. Most of the engineering effort went into the second part.

### 2.3 Scope

The project covers the course syllabus from preprocessing to neural networks:

| Lecture | Topic | Where it is used |
| :-- | :-- | :-- |
| W3 | Data preprocessing, feature engineering, dimensionality reduction | EDA, hand-crafted features, PCA sweep |
| W4 | Linear and logistic regression | Logistic regression |
| W5 | Model evaluation, cross-validation, bias–variance | Nested CV, learning curves, significance tests |
| W6 | k-NN, SVM, trees, ensembles, clustering | Six classical models, k-means |
| W7 | Neural networks, CNNs | MLP, fine-tuned ResNet18, Grad-CAM |

---

## 3. Research questions

| | Research question | Lecture | Answered in |
| :-- | :-- | :-- | :-- |
| **RQ1** | Do classical models on pretrained (frozen) features match a fine-tuned CNN? | W7 | §9.5 |
| **RQ2** | Do deep features beat hand-crafted features? | W3, W7 | §9.2 |
| **RQ3** | How many PCA components of the deep features are needed? | W3 | §9.3 |
| **RQ4** | Do ensembles beat a single decision tree and logistic regression? | W4, W6 | §9.2 |
| **RQ5** | Do k-means clusters (no labels) match the diagnostic classes? | W6 | §9.7 |
| **RQ6** | Where does the CNN fail, and does it look at the lesion? | W7 | §9.8 |

---

## 4. Dataset and exploratory data analysis

### 4.1 The BUSI dataset

**Breast Ultrasound Images (BUSI)** (Al-Dhabyani et al., 2020) was collected in 2018 at Baheya Hospital, Cairo, from
600 women aged 25–75. It contains 780 PNG images, each with one or more lesion masks drawn by radiologists. The
images are greyscale (stored as RGB) and have different sizes (around 500 × 600 pixels on average).

| Class | Images | Share | Median size (W × H) | Mean grey level | Median lesion area | Images with ≥ 2 lesions |
| :-- | --: | --: | :-- | --: | --: | --: |
| Normal | 133 | 17.1% | 616 × 493 | 81.0 | — (no lesion) | 0 |
| Benign | 437 | 56.0% | 563 × 471 | 86.3 | 3.8% of image | 16 |
| Malignant | 210 | 26.9% | 564 × 474 | 79.8 | 12.0% of image | 1 |
| **Total** | **780** | | | | | **17** |

*Source: `results/tables/eda_summary.csv`, `results/tables/eda_per_image.csv`.*

![EDA overview](../results/figures/eda_overview.png)

*Figure 1. Class counts, original image sizes, mean grey level and lesion area by class.*

![Example images](../results/figures/eda_examples.png)

*Figure 2. Six random images per class, resized to 224 × 224, with the lesion mask outlined in yellow.*

### 4.2 What the EDA shows

1. **Class imbalance (56 / 27 / 17%).** A model that always says "benign" reaches 56% accuracy. Accuracy is therefore
   a misleading metric here. The main metric is **macro-F1** (the unweighted mean of the three per-class F1 scores),
   and every model that supports it uses class weights inversely proportional to class frequency.
2. **Image size differs by class.** Normal images are larger on average (mean width 651 px vs 598–613 px for the other
   classes; many normal images are about 800 × 700). Every image is stretched to 224 × 224 by its own aspect ratio, so
   a model could in principle learn the class from the shape of the stretching rather than from the tissue. We
   measure this risk with an **image-size-only baseline** (§9.2).
3. **Lesion size differs by class.** Malignant lesions cover a median 12% of the image, benign lesions 3.8%. Lesion
   size is a legitimate clinical cue (malignant tumours tend to be larger and irregular).
4. **Burned-in annotations.** Several images contain scanner text (e.g. "RT AXILLA", clock positions such as
   "LT10:00") or calipers (crosses drawn by the radiologist to measure the lesion). These are potential shortcuts that
   a model could learn instead of the anatomy (examined with Grad-CAM in §9.8).
5. **Multiple lesions.** 17 images have two or three masks; we use the union of all masks of an image.

### 4.3 Preprocessing

Each image is converted to single-channel greyscale and resized to **224 × 224** with bilinear interpolation (masks
with nearest-neighbour interpolation, then thresholded at 127). The arrays are cached once in
`artifacts/busi_224.npz`, so every later step reads exactly the same pixels. No step uses the masks as model input;
they are used only for EDA and for scoring Grad-CAM.

---

## 5. Data quality: near-duplicate images

### 5.1 Why duplicates matter

If the same scan (or a near-identical copy) is in both the training and the test set, the model is tested on an
image it has effectively already seen, and every score is inflated. With small datasets this can easily be larger
than the real difference between models.

### 5.2 Detection method

Near-duplicates are found in two stages (`busi_ml/data.py: find_duplicates`):

1. **Perceptual hash (candidate search).** Each image is reduced to 32 × 32, transformed with a 2-D discrete cosine
   transform (DCT), and the 8 × 8 lowest-frequency coefficients are compared with their median to give a 64-bit hash.
   Pairs whose hashes differ by **at most 10 bits** (Hamming distance) are candidates.
2. **Pixel correlation (confirmation).** The Pearson correlation of the standardised 64 × 64 thumbnails of each
   candidate pair must be **at least 0.87**.

The threshold was set by inspecting the pairs: every pair from r = 0.877 upwards was the same scan (often one copy
with caliper marks and one without, or two consecutive video frames), and below about 0.87 the pairs were different
scans that only looked alike.

Confirmed pairs are linked with **union-find** into **duplicate groups**. A group is never split between training and
test (§7.1).

### 5.3 Findings

| Quantity | Value |
| :-- | --: |
| Near-duplicate pairs | **217** |
| Images that have at least one near-copy | **320 of 780 (41%)** |
| Duplicate groups (size ≥ 2) | 142 |
| Largest group | 7 images |
| Pairs with **conflicting labels** | **10** |

*Source: `results/tables/duplicates.csv`.*

The 10 conflicting pairs:

| Image A | Image B | Hash distance | Correlation |
| :-- | :-- | --: | --: |
| normal (1) | benign (269) | 2 | 0.988 |
| normal (34) | benign (437) | 2 | 0.991 |
| benign (42) | malignant (51) | 0 | 0.996 |
| benign (85) | malignant (52) | 2 | 0.972 |
| benign (131) | malignant (51) | 2 | 0.996 |
| benign (164) | malignant (52) | 2 | 0.954 |
| benign (333) | malignant (77) | 4 | 0.944 |
| benign (399) | malignant (93) | 0 | 0.997 |
| benign (406) | malignant (94) | 2 | 0.938 |
| benign (433) | malignant (145) | 0 | **1.000** |

The same scan filed under two different diagnoses is **label noise** that no model can get fully right. BUSI gives no
way to know which label is correct, so these images are kept, but each pair stays inside one fold.

![Duplicate pairs](../results/figures/eda_duplicates.png)

*Figure 3. Examples of near-duplicate pairs found (top and bottom rows), with their thumbnail correlation.*

### 5.4 Measured effect of ignoring duplicates

To quantify the leakage, the notebook re-runs the same nested-CV code on repeat 0 with two split designs: the
duplicate-aware folds used everywhere in this project, and "naive" folds where every image is its own group.
Features: frozen ResNet18.

| Model | Duplicate-aware (used) | Naive (duplicates ignored) | Inflation |
| :-- | --: | --: | --: |
| Logistic regression | 0.740 | 0.766 | **+0.026** |
| 1-nearest neighbour | 0.669 | 0.745 | **+0.076** |

For many test images, the "nearest neighbour" in a naive split is simply their own copy in the training set. That
gain is leakage, not learning, and it is **larger than the gap between the best CNN and the best classical model**
(0.040). The check in the notebook confirms that **0 duplicate groups** are split between training and test across
all 15 folds.

---

## 6. Methods

### 6.1 Overview

```
780 images → greyscale, 224 × 224
   ├─ Hand-crafted features (39): intensity, GLCM texture, LBP ─┐
   ├─ ResNet18 features (512, frozen ImageNet) ────────────────┼─→ 8 classical models (tuned by inner grid search)
   ├─ Image size only (3): sanity baseline ────────────────────┘
   └─ ResNet18 fine-tuned end to end (CNN)
→ the same 15 outer folds for every system → paired comparison and significance tests
→ PCA sweep, learning curves, k-means clustering, Grad-CAM error analysis
```

### 6.2 Feature sets

None of the feature extractors uses labels or masks, so computing them once on all 780 images leaks no test
information. Everything that **is** fitted to data (scaling, PCA) is fitted later inside each training fold.

#### Hand-crafted features (39)

Computed per image by `busi_ml/features.py: handcrafted_one`:

| Group | Features | Count |
| :-- | :-- | --: |
| First-order intensity statistics | mean, standard deviation, skewness, kurtosis, 10/25/50/75/90th percentiles, Shannon entropy of the grey-level histogram, fraction of dark pixels (< 30) | 11 |
| GLCM texture (Haralick) | contrast, dissimilarity, homogeneity, energy, correlation, ASM; on 32 grey levels, at distances 1, 3, 5, averaged over 4 directions (0°, 45°, 90°, 135°) | 18 |
| Local binary patterns | normalised histogram of uniform LBP codes (P = 8, R = 1) | 10 |
| **Total** | | **39** |

These are classic radiomics-style descriptors: the dark fraction and intensity percentiles capture hypoechoic
(dark) regions typical of lesions; GLCM and LBP capture speckle and tissue texture.

#### Frozen ResNet18 features (512)

A ResNet18 (He et al., 2016) pretrained on ImageNet, with its classification layer replaced by the identity. The
greyscale image is repeated to three channels and normalised with the ImageNet mean and standard deviation; the
512-dimensional output of the global average pool is the feature vector. The network is **not trained on BUSI**. The
same extractor is used in the authors' separate Quantum Computing course project.

#### Image size only (3): sanity baseline

The original width, height and aspect ratio. This set should be useless for diagnosis; if it predicts the class, the
size/stretching shortcut is real.

### 6.3 Classical models

All models are scikit-learn `Pipeline`s that start with a `StandardScaler`, so scaling is fitted on the training part
only. Class-weighted models use `class_weight="balanced"`.

| Model | Fixed settings | Hyperparameter grid (inner search) | Lecture |
| :-- | :-- | :-- | :-- |
| Logistic regression | balanced weights, `max_iter=5000` | C ∈ {0.001, 0.01, 0.1, 1, 10} | W4 |
| k-nearest neighbours | — | k ∈ {3, 5, 9, 15, 25}; weights ∈ {uniform, distance} | W6 |
| SVM (linear) | balanced weights, Platt-scaled probabilities | C ∈ {0.0001, 0.001, 0.01, 0.1, 1} | W6 |
| SVM (RBF) | balanced weights, Platt-scaled probabilities | C ∈ {0.1, 1, 10, 100}; γ ∈ {scale, 0.1, 0.01} | W6 |
| Decision tree | balanced weights | max depth ∈ {2, 3, 5, 8, None}; min leaf ∈ {1, 5, 10} | W6 |
| Random forest | 500 trees, balanced weights | max features ∈ {√p, 0.2}; min leaf ∈ {1, 3} | W6 |
| Gradient boosting (histogram) | 300 iterations, balanced weights, no early stopping | learning rate ∈ {0.03, 0.1}; max leaves ∈ {7, 15}; L2 ∈ {0, 1} | W6 |
| MLP | Adam, early stopping (patience 20), `max_iter=1000` | hidden layers ∈ {(64), (256), (256, 64)}; α ∈ {1e-4, 1e-2, 1} | W7 |

The grid search maximises macro-F1. The hyperparameters most often chosen across the 15 outer folds are listed in
Appendix B.

### 6.4 Fine-tuned CNN

`busi_ml/cnn.py`, `scripts/05_finetune_cnn.py`:

| Setting | Value |
| :-- | :-- |
| Architecture | ResNet18, ImageNet weights, new 512 → 3 linear output layer; all layers trained |
| Input | greyscale 224 × 224 repeated to 3 channels, ImageNet normalisation |
| Loss | cross-entropy with class weights *n* / (3 · *n*<sub>c</sub>) |
| Optimiser | AdamW, learning rate 3 · 10⁻⁴, weight decay 10⁻⁴ |
| Schedule | cosine annealing over 40 epochs |
| Batch size | 32 (last incomplete batch dropped) |
| Early stopping | on weighted validation loss, patience 8 epochs, best weights restored |
| Validation set | 1/7 of each outer training part, whole duplicate groups, stratified (`StratifiedGroupKFold(7)`) |
| Augmentation (training only) | random resized crop (80–100% area, aspect 0.9–1.1), horizontal flip, rotation ±10°, brightness and contrast jitter ±20% |
| Precision | fp32 (see below) |
| Seeds | fixed per fold: `SEED + 10·repeat + fold` |

**Augmentation choices.** Ultrasound has a fixed orientation (the probe is always at the top of the image), so there
are no vertical flips and no large rotations; a horizontal flip corresponds to imaging the other breast.

**Mixed precision.** On the GTX 1650 (Turing TU117) used for training, fp16 convolutions returned NaN outputs for some
batch sizes (e.g. a final batch of 25 images) while fp32 was correct, so automatic mixed precision is off by default
(`BUSI_AMP=1` turns it on for other GPUs). The training loop raises an error if the training or validation loss is
ever not finite.

**Hyperparameters.** The CNN was configured by hand with one setting, not tuned by a nested search (see §11).

### 6.5 Dimensionality reduction (PCA sweep)

PCA with *k* ∈ {2, 4, 8, 16, 32, 64, 128, 256} components is inserted into the pipeline
(`StandardScaler → PCA(k) → StandardScaler → classifier`), fitted inside each training fold, followed by logistic
regression or the RBF SVM, tuned by the same inner grid and scored on all 15 outer folds. *k* stops at 256 because the
inner training folds contain only about 415 images; *k* = 512 (no PCA) is taken from the main comparison.

### 6.6 Learning curves

On the 5 folds of repeat 0, each model is trained on a stratified 10%, 20%, 35%, 50%, 75% and 100% of the outer
training part (62 to 624 images), tuned by a 3-fold inner grid search, and scored on both its own training data and
the held-out fold. Models: logistic regression, RBF SVM and random forest on ResNet18 features, and random forest on
hand-crafted features.

### 6.7 Clustering

k-means (20 initialisations) with *k* = 2 … 10 on standardised features: ResNet18 reduced to 50 PCA components, and
the hand-crafted set. Labels are used only to **score** the clusters, never to form them:

- **inertia** (within-cluster sum of squares) for the elbow method;
- **silhouette score** (cluster separation, −1 to 1);
- **adjusted Rand index (ARI)** and **normalised mutual information (NMI)** against the true classes (ARI = 0 for a
  random assignment, 1 for a perfect match).

A 2-D t-SNE map (perplexity 30) is drawn for display only.

### 6.8 Grad-CAM error analysis

Grad-CAM (Selvaraju et al., 2017) weights the activation maps of the last convolutional block (`layer4`) by the
spatially averaged gradient of the predicted class score, applies a ReLU, and upsamples the result to 224 × 224.
Every image is explained by the **repeat-0 CNN that did not see it during training** (the model of its own outer
fold). For benign and malignant images, the map is compared with the radiologists' mask, dilated by 5 pixels:

- **Pointing game:** is the hottest pixel of the map inside the lesion?
- **Energy inside:** the share of the map's total weight that falls inside the lesion. A map that ignores the lesion
  would score about the lesion's share of the image, which is reported alongside as the chance level.

---

## 7. Evaluation design

### 7.1 Outer loop: shared, duplicate-aware folds

- **5-fold stratified cross-validation, repeated 3 times = 15 outer test folds** (`StratifiedGroupKFold`, a different
  shuffle seed per repeat). Every image is tested exactly once per repeat.
- **Duplicate groups stay together**: a group is entirely in training or entirely in test.
- The folds are computed **once** and saved in `artifacts/splits.json`. **Every system, including the CNN, is scored on
  exactly the same 15 folds**, so any two systems can be compared fold by fold.
- The folds are well balanced: every test fold has 156 images (26–27 normal, 87–88 benign, 42 malignant).

### 7.2 Inner loop: hyperparameter tuning (nested cross-validation)

Inside each outer training part (624 images), `GridSearchCV` with a **3-fold `StratifiedGroupKFold`** (also keeping
duplicate groups together) picks the hyperparameters that maximise macro-F1. The best setting is refitted on the whole
training part and predicts the outer test fold **once**. The test fold never influences any choice.

For the CNN, the inner loop is replaced by a single grouped validation split (1/7 of the training part) used for early
stopping.

### 7.3 Leakage controls

| Risk | Control |
| :-- | :-- |
| Duplicate scans across train and test | duplicate groups kept together in both outer and inner folds |
| Hyperparameters chosen on test data | nested CV; CNN early stopping on a validation split carved out of the training part |
| Scaler or PCA fitted on test data | both are steps inside the scikit-learn `Pipeline` |
| Feature extraction uses test labels | extractors use neither labels nor masks |
| Data augmentation applied to test data | augmentation only in the training `Dataset` |

### 7.4 Metrics

Computed per outer fold from the predicted class probabilities (`busi_ml/evaluation.py: metrics`); the predicted class
is the most probable one.

| Metric | Why |
| :-- | :-- |
| **Macro-F1** (primary) | treats all three classes equally despite imbalance |
| Balanced accuracy | mean per-class recall |
| Accuracy | reported for completeness; misleading under imbalance |
| Macro one-vs-rest ROC AUC | threshold-free ranking quality |
| Per-class recall and precision | where each model fails |
| Malignant sensitivity, specificity and AUC (malignant vs rest) | the clinically most important binary view: a missed cancer is the costliest error |
| Train macro-F1 and train–test gap | overfitting |

### 7.5 Uncertainty and significance testing

- **Mean ± standard deviation** over the 15 outer folds.
- **95% percentile bootstrap interval** of macro-F1 (2,000 resamples of the pooled out-of-fold predictions of repeat 0).
- **Nadeau–Bengio corrected resampled t-test** (Nadeau & Bengio, 2003) for comparing two systems on the same folds.
  The ordinary paired t-test treats the 15 fold scores as independent, but the training sets of different folds overlap
  heavily, which makes it far too optimistic. The corrected test inflates the variance of the mean difference:

  $$t = \frac{\bar d}{\sqrt{\left(\frac{1}{k} + \frac{n_{\text{test}}}{n_{\text{train}}}\right)\hat\sigma_d^2}}, \qquad k = 15,\; n_{\text{test}} = 156,\; n_{\text{train}} = 624,$$

  with *k* − 1 = 14 degrees of freedom.

---

## 8. Implementation and reproducibility

### 8.1 Code structure

```
project/
├── busi_ml/                    the Python package
│   ├── data.py                 loading, near-duplicate detection, the shared CV splits
│   ├── features.py             hand-crafted features and frozen ResNet18 features
│   ├── models.py               the scikit-learn pipelines and their hyperparameter grids
│   ├── evaluation.py           metrics, nested CV, bootstrap intervals, corrected resampled t-test
│   └── cnn.py                  ResNet18 fine-tuning and Grad-CAM
├── scripts/                    run in order; each writes to results/ and artifacts/
│   ├── 01_prepare_data.py              EDA, duplicate check, splits
│   ├── 02_extract_features.py          hand-crafted + ResNet18 + size features
│   ├── 03_compare_classical_models.py  8 models × 3 feature sets, nested CV
│   ├── 04_pca_and_learning_curves.py   PCA sweep and learning curves
│   ├── 05_finetune_cnn.py              ResNet18 fine-tuned on the same 15 folds
│   ├── 06_clustering.py                k-means, elbow, silhouette, ARI, t-SNE
│   ├── 07_gradcam_error_analysis.py    does the CNN look at the lesion?
│   ├── 08_final_comparison.py          final tables, paired tests, figures
│   └── run_all.sh
├── notebooks/busi_classification.ipynb  walk-through of every result (loads saved outputs)
├── results/tables/ (19 CSV), results/figures/ (11 PNG), results/logs/
└── artifacts/                  cached arrays, features, splits, out-of-fold predictions, CNN weights
```

### 8.2 Environment and runtime

- Python 3.11–3.12, dependencies pinned with **uv** (`pyproject.toml`, `uv.lock`); PyTorch and torchvision from the
  CUDA 12.4 wheel index; scikit-learn ≥ 1.5 and < 1.11 (1.11 removes `SVC(probability=True)`).
- Hardware used: 8-core CPU and an NVIDIA GTX 1650 (4 GB).
- The full pipeline takes about 1.5–2 hours. The GPU chain (CNN, 15 folds) took about 15 minutes (40 s – 1.7 min per
  fold); the CPU chain (classical models, PCA sweep, learning curves, clustering) ran in parallel for about 50 minutes.

```bash
uv sync
./scripts/run_all.sh            # or one step at a time: uv run python scripts/01_prepare_data.py
```

`BUSI_JOBS` sets the number of CPU processes for grid searches (default 8). Steps 3 and 5 save after every model or
fold and step 5 is resumable.

### 8.3 Determinism

Fixed seeds throughout (`SEED = 0`): fold shuffling, model random states, PyTorch and NumPy generators, the data-loader
generator and the bootstrap. The splits file is written once and reused, so reruns of any single step see identical
folds.

---

## 9. Results

All numbers are means over the 15 outer folds unless stated otherwise.

### 9.1 Overall comparison

![Model comparison](../results/figures/final_model_comparison.png)

*Figure 4. Macro-F1 (mean ± sd over 15 folds) for all 25 systems. Grey: image size only; green: hand-crafted; blue:
frozen ResNet18 features; red: fine-tuned CNN.*

**Top systems (full table of all 25 systems in Appendix A):**

| Rank | System | Macro-F1 (± sd) | 95% CI | Bal. acc. | Macro-AUC | Malignant recall | Train–test gap | Fit time / fold |
| --: | :-- | :-- | :-- | --: | --: | --: | --: | --: |
| 1 | **ResNet18 fine-tuned** · image | **0.783 ± 0.051** | [0.747, 0.811] | **0.803** | **0.931** | **0.837** | 0.170 | 55.6 s (GPU) |
| 2 | SVM (RBF) · ResNet18 | 0.744 ± 0.045 | [0.713, 0.780] | 0.736 | 0.897 | 0.673 | 0.236 | 2.2 s |
| 3 | Gradient boosting · ResNet18 | 0.738 ± 0.042 | [0.705, 0.773] | 0.737 | 0.892 | 0.679 | 0.261 | 125.3 s |
| 4 | MLP · ResNet18 | 0.735 ± 0.046 | [0.708, 0.775] | 0.737 | 0.893 | 0.686 | 0.230 | 2.6 s |
| 5 | Logistic regression · ResNet18 | 0.727 ± 0.044 | [0.705, 0.771] | 0.753 | 0.892 | 0.735 | 0.214 | 0.6 s |
| 6 | SVM (linear) · ResNet18 | 0.722 ± 0.058 | [0.703, 0.773] | 0.720 | 0.880 | 0.644 | 0.209 | 0.8 s |
| 7 | Random forest · ResNet18 | 0.721 ± 0.037 | [0.684, 0.751] | 0.727 | 0.885 | 0.659 | 0.273 | 11.4 s |
| 8 | k-NN · ResNet18 | 0.677 ± 0.039 | [0.636, 0.706] | 0.714 | 0.862 | 0.640 | 0.322 | 0.4 s |
| 9 | Decision tree · ResNet18 | 0.586 ± 0.051 | [0.556, 0.632] | 0.613 | 0.735 | 0.602 | 0.250 | 0.8 s |
| 10 | Logistic regression · hand-crafted | 0.578 ± 0.035 | [0.531, 0.604] | 0.619 | 0.777 | 0.713 | 0.083 | 0.3 s |

Chance level for macro-F1 with three classes is about 0.33. Fit time for classical models includes the inner grid
search.

### 9.2 Feature sets and model families (RQ2, RQ4)

**Best model per feature set:**

| Feature set | Best model | Macro-F1 | Range across the 8 models |
| :-- | :-- | --: | :-- |
| Frozen ResNet18 (512) | SVM (RBF) | 0.744 | 0.586 – 0.744 |
| Hand-crafted (39) | Logistic regression | 0.578 | 0.442 – 0.578 |
| Image size only (3) | Gradient boosting | 0.459 | 0.241 – 0.459 |

**RQ2: deep vs hand-crafted features.** The best ResNet18-feature model beats the best hand-crafted model by
**0.166 macro-F1** (corrected t = 7.00, **p < 0.001**). Every one of the eight models is better on ResNet18 features
than on hand-crafted features, by 0.14 (decision tree) to 0.25 (MLP). Features learned on ImageNet photographs
transfer to ultrasound better than texture statistics designed by hand.

**Representation matters more than the algorithm.** Changing the representation moved the best score by about 0.17;
on ResNet18 features, six of eight models land within 0.72–0.74, a spread of about 0.02.

**RQ4: ensembles.** On ResNet18 features, random forest (0.721) and gradient boosting (0.738) lift a single decision
tree (0.586) by 0.14–0.15, which is exactly what bagging and boosting are for: averaging many high-variance trees
lowers the variance. But they are **no better than plain logistic regression (0.727) or the RBF SVM (0.744)**: all
within about 0.02 and statistically indistinguishable. With 512 informative features and about 600 training images,
a (nearly) linear boundary is already about as good as the data allow. Gradient boosting is also by far the slowest
classical model (125 s per fold including the grid search). On hand-crafted features, the class-weighted logistic
regression is best, and the tree ensembles (0.527–0.536) still beat the single tree (0.442).

**Overfitting.** Trees and ensembles fit the training data almost perfectly (training macro-F1 0.98–1.00), with
train–test gaps up to 0.47 (gradient boosting on hand-crafted features). Logistic regression and the linear SVM have
the smallest gaps (0.07–0.08 on hand-crafted, 0.21 on ResNet18 features); their inner searches preferred strong
regularisation on the 512 deep features (C = 0.01 in 11 of 15 folds for logistic regression).

**Failure mode on hand-crafted features.** Most hand-crafted models almost never recognise **normal** images (normal
recall 0.13–0.28 for k-NN, MLP, linear SVM, RBF SVM, gradient boosting and random forest), collapsing normal into
benign. Only logistic regression keeps a usable normal recall (0.61). Intensity and global texture statistics do not
distinguish healthy tissue from tissue containing a small benign lesion.

**The size shortcut is real but small.** Image size alone gives tree models a macro-F1 of 0.43–0.46, above chance
(0.33), confirming that the original image dimensions carry some class information (mainly separating the larger
normal images). Linear models and SVMs get nothing from it (0.24–0.30): they fall back to predicting the majority
class (the linear SVM predicted *benign* for every image in every fold). The effect of this shortcut on image-based
models cannot be removed completely, because the stretching is visible in the resized image; it is a limitation of the
dataset.

### 9.3 How many PCA components are needed? (RQ3)

| *k* | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 (no PCA) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Logistic regression | 0.533 | 0.613 | 0.644 | 0.675 | 0.698 | **0.716** | 0.708 | 0.658 | 0.727 |
| SVM (RBF) | 0.488 | 0.642 | 0.678 | 0.716 | 0.734 | **0.736** | 0.724 | 0.681 | 0.744 |

*Macro-F1, mean over 15 folds (sd 0.03–0.05). Source: `results/tables/pca_sweep.csv`.*

![PCA sweep](../results/figures/pca_sweep.png)

*Figure 5. Macro-F1 against the number of PCA components of the ResNet18 features.*

Macro-F1 rises quickly up to **32–64 components** (0.72–0.74) and then stops improving. At 256 components it drops
again (0.66–0.68): with 256 components and only ~415 images in an inner training fold, the trailing components mostly
describe noise that the classifier then fits, and the inner grid cannot compensate. Without PCA, the 512 standardised
features do slightly better again (0.73–0.74), probably because the strongly regularised linear and RBF models weight all
directions jointly rather than relying on a noisy subspace.

**Answer to RQ3: about 32–64 components carry as much as all 512 features**, an 8–16× smaller input for
practically the same quality (the difference to 512 is about 0.01, well inside the fold-to-fold spread).

### 9.4 Learning curves: bias vs variance

| Training images | 62 | 124 | 218 | 312 | 468 | 624 |
| :-- | --: | --: | --: | --: | --: | --: |
| Logistic regression · ResNet18 (held-out) | 0.653 | 0.693 | 0.704 | 0.719 | 0.741 | 0.713 |
| SVM (RBF) · ResNet18 (held-out) | 0.583 | 0.673 | 0.720 | 0.733 | 0.746 | 0.735 |
| Random forest · ResNet18 (held-out) | 0.638 | 0.679 | 0.690 | 0.702 | 0.730 | 0.728 |
| Random forest · hand-crafted (held-out) | 0.461 | 0.479 | 0.483 | 0.507 | 0.550 | 0.523 |
| Training macro-F1 (all four) | 0.97–1.00 | 0.98–1.00 | 0.97–1.00 | 0.99–1.00 | 0.94–1.00 | 0.98–1.00 |

*Mean over the 5 folds of repeat 0. Source: `results/tables/learning_curves.csv`.*

![Learning curves](../results/figures/learning_curves.png)

*Figure 6. Training (grey) and held-out (blue) macro-F1 against training-set size, ± sd over 5 folds.*

On ResNet18 features the held-out score rises from 0.58–0.65 with 62 images to 0.73–0.75 with 468; the final step to
624 changes it by less than the fold-to-fold noise. Training scores stay near 1.0 throughout, **0.25–0.30 above** the
held-out scores (0.47 for random forest on hand-crafted features). This persistent large gap is the **high-variance**
pattern from W5: the models fit their training data far better than new data. Regularisation, augmentation and above
all more *independent* images would help more than a more flexible model. The flattening of the curve between 468 and
624 images also suggests that simply adding more near-duplicate images would not help; new patients would.

### 9.5 Fine-tuned CNN vs classical models (RQ1)

**Per-fold CNN results:**

| Repeat | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
| :-- | --: | --: | --: | --: | --: | --: |
| 0 | 0.809 | 0.776 | 0.678 | 0.741 | 0.888 | 0.778 |
| 1 | 0.749 | 0.790 | 0.774 | 0.849 | 0.743 | 0.781 |
| 2 | 0.794 | 0.781 | 0.748 | 0.842 | 0.789 | 0.791 |

Early stopping chose a median best epoch of 7 (range 3–31); training ran for 11–39 epochs (median 15). Training
macro-F1 of the final weights averaged 0.954, a train–test gap of 0.17, the **smallest among all systems on deep
features**, thanks to augmentation and early stopping.

**Head-to-head with the best classical system:**

| | Macro-F1 | Macro-AUC | Normal recall | Benign recall | Malignant recall | Malignant specificity | Malignant AUC | Fit / fold |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| **ResNet18 fine-tuned** | **0.783 ± 0.051** | **0.931** | **0.792** | 0.782 | **0.837** | 0.868 | **0.931** | ~56 s on GPU |
| SVM (RBF) · ResNet18 features | 0.744 ± 0.045 | 0.897 | 0.702 | **0.832** | 0.673 | **0.896** | 0.893 | ~2 s on CPU |

**Significance (corrected resampled t-test, CNN vs each system, macro-F1):**

| CNN vs | Difference | t | p | Significant at 0.05? |
| :-- | --: | --: | --: | :-- |
| SVM (RBF) · ResNet18 | +0.040 | 1.15 | 0.271 | no |
| Gradient boosting · ResNet18 | +0.046 | 1.25 | 0.231 | no |
| MLP · ResNet18 | +0.048 | 1.27 | 0.225 | no |
| Logistic regression · ResNet18 | +0.057 | 1.63 | 0.125 | no |
| SVM (linear) · ResNet18 | +0.061 | 1.43 | 0.176 | no |
| Random forest · ResNet18 | +0.063 | 2.03 | 0.062 | no (borderline) |
| k-NN · ResNet18 | +0.106 | 3.81 | 0.002 | **yes** |
| Decision tree · ResNet18 | +0.197 | 4.80 | < 0.001 | **yes** |
| every hand-crafted and size-only system | +0.21 to +0.54 | 5.8 to 18.6 | < 0.001 | **yes** |

*Source: `results/tables/final_paired_tests.csv`.*

**Answer to RQ1.** The fine-tuned CNN has the best mean macro-F1 (0.783 vs 0.744), but the corrected test cannot
separate it from the RBF SVM on frozen features (difference 0.040, p = 0.27), nor from any of the six strong classical
models on ResNet18 features. The fold-to-fold standard deviation (≈ 0.05) is as large as the gap. The CNN is
significantly better only than k-NN, the decision tree, and every hand-crafted or size-only system.

**Where the CNN does differ** is **malignant recall: 0.84 vs 0.60–0.74** for the classical models on ResNet18
features (0.67 for the RBF SVM). Clinically, a missed malignant lesion is the costliest error, so this matters even
though the overall macro-F1 difference is not significant. (Malignant recall was not formally tested; see §11.) The
price is a lower malignant specificity (0.868 vs 0.896): the CNN flags more benign lesions as malignant.

**Cost.** The RBF SVM on frozen features trains in about 2 seconds per fold on a CPU, including its grid search; the
CNN needs about a minute per fold on a GPU. For a near-identical macro-F1 the classical pipeline is 25× cheaper, but
the CNN gives better malignant sensitivity.

### 9.6 Confusion matrices, binary view and calibration

![Confusion matrices](../results/figures/final_confusion_matrices.png)

*Figure 7. Row-normalised confusion matrices, out-of-fold predictions pooled over all 3 repeats (2,340 predictions).*

**Counts (pooled over the 3 repeats; rows = true class, columns = predicted):**

| True \ Predicted | CNN: normal | CNN: benign | CNN: malignant | SVM: normal | SVM: benign | SVM: malignant |
| :-- | --: | --: | --: | --: | --: | --: |
| Normal (399) | **316** (79%) | 43 | 40 | **280** (70%) | 92 | 27 |
| Benign (1,311) | 100 | **1,025** (78%) | 186 | 69 | **1,091** (83%) | 151 |
| Malignant (630) | 19 | 84 | **527** (84%) | 19 | 187 | **424** (67%) |

The SVM's main weakness is **malignant → benign** (30% of malignant cases, vs 13% for the CNN), which is the
dangerous direction. The CNN's main weaknesses are **benign → malignant** (14%) and **benign → normal** (8%). Very few
malignant images are called normal by either model (3%).

**Binary view: malignant vs not malignant.** The CNN reaches sensitivity 0.837, specificity 0.868 and AUC 0.931;
the RBF SVM sensitivity 0.673, specificity 0.896, AUC 0.893; logistic regression on ResNet18 features sensitivity
0.735, specificity 0.853, AUC 0.880 (`results/tables/final_binary.csv`).

![Calibration](../results/figures/final_calibration.png)

*Figure 8. Calibration of the predicted malignant probability, repeat 0, out-of-fold.*

**Calibration.** The SVM's Platt-scaled probabilities lie close to the diagonal. The CNN is **over-confident**: in the
bin where it predicts about 50% malignant, only about 20% are; its probabilities cluster near 0 and 1. Despite this,
the CNN has the lower Brier score for the malignant probability (0.095–0.107 across repeats, vs 0.109–0.114 for the
SVM and 0.117–0.128 for logistic regression), because it separates the classes better. If the CNN's probabilities were
to be used as risk scores, post-hoc calibration (e.g. temperature scaling on the validation split) would be needed.

### 9.7 Clustering without labels (RQ5)

| Features | *k* | Silhouette | ARI | NMI |
| :-- | --: | --: | --: | --: |
| ResNet18 → PCA 50 | 2 | 0.138 | 0.025 | 0.088 |
| ResNet18 → PCA 50 | **3** | 0.124 | **−0.002** | 0.093 |
| ResNet18 → PCA 50 | 5 (best ARI) | 0.047 | 0.075 | 0.156 |
| Hand-crafted | 2 | 0.293 | 0.078 | 0.036 |
| Hand-crafted | **3** | 0.244 | **0.032** | 0.036 |

*Source: `results/tables/clustering_scores.csv` (all k = 2 … 10).*

**Contingency at k = 3:**

| Cluster | ResNet18: normal | benign | malignant | Hand-crafted: normal | benign | malignant |
| :-- | --: | --: | --: | --: | --: | --: |
| 0 | **113** | 175 | 150 | 56 | 204 | 41 |
| 1 | 16 | 103 | 40 | 61 | 207 | 148 |
| 2 | 4 | 159 | 20 | 16 | 26 | 21 |

![Clustering scores](../results/figures/clustering_scores.png)

*Figure 9. Elbow (inertia), silhouette and ARI against k.*

![t-SNE](../results/figures/clustering_tsne.png)

*Figure 10. t-SNE maps coloured by true class (left) and k-means cluster at k = 3 (right). For display only.*

**Answer to RQ5.** Without labels, k-means does **not** rediscover the diagnostic classes: at k = 3 the ARI is about
0 for both feature sets, no k reaches an ARI above 0.08, and the inertia curves show no clear elbow. Silhouette scores
are low (0.12 for ResNet18 features), so the data have little cluster structure at all. There is partial structure:
one ResNet18 cluster holds 113 of the 133 normal images (85%), and another is 87% benign. **Benign and malignant are
not separated at all.** What unsupervised features group together (most likely brightness, imaging depth, scanner and
preset) is not what the diagnosis depends on, which is why supervised learning is needed. That the frozen features
still support 0.74 macro-F1 with a supervised classifier shows the diagnostic information is present, but in
directions that do not dominate the variance.

### 9.8 Error analysis with Grad-CAM (RQ6)

| True class | CNN correct? | Images | Pointing game (hottest pixel in lesion) | Map energy inside lesion | Lesion share of image (chance) |
| :-- | :-- | --: | --: | --: | --: |
| Malignant | yes | 174 | **78.7%** | **40.0%** | 19.5% |
| Malignant | no | 36 | 52.8% | 20.1% | 11.0% |
| Benign | yes | 348 | 56.6% | 18.4% | 7.8% |
| Benign | no | 89 | 31.5% | 20.0% | 12.9% |

*Repeat-0 models, every image explained by the model that did not train on it. Overall pointing game 58.9%; overall
repeat-0 accuracy 79.9%. Source: `results/tables/gradcam_summary.csv`.*

![Grad-CAM examples](../results/figures/gradcam_examples.png)

*Figure 11. Grad-CAM examples of correct and misclassified benign and malignant images (red title =
misclassified). Outline = lesion mask.*

**Answer to RQ6.**

1. **When the CNN is right, it mostly looks at the lesion.** For correctly classified malignant images, the hottest
   point is on the lesion 79% of the time, and 40% of the map's weight lies on the lesion, about **twice** the
   lesion's share of the image. For correct benign predictions the map energy on the lesion is 2.4× chance.
2. **Many errors come from looking elsewhere.** The pointing-game hit rate drops from 79% to 53% for misclassified
   malignant images and from 57% to 31% for misclassified benign images. For misclassified benign images, the map
   energy on the lesion (20%) is only 1.5× chance.
3. **Small lesions are harder.** Misclassified malignant lesions are smaller on average (11% of the image vs 19.5% for
   correct ones), while misclassified benign lesions are larger (12.9% vs 7.8%). The CNN partly uses **lesion size**
   as a malignancy cue, which matches the EDA but fails for small cancers and large benign masses.
4. **Shortcut learning.** In several examples the map sits on **burned-in scanner text** ("lt axilla", "LT10:00") or
   caliper marks rather than on tissue. The model has partly learned annotations, a shortcut that would not exist on
   clean images from another hospital. This was observed in examples and **not counted systematically**.

---

## 10. Discussion

### 10.1 The evaluation design mattered as much as the models

The single largest effect we measured that was *not* about the representation was **data leakage from
near-duplicates**: +0.08 macro-F1 for 1-NN and +0.03 for logistic regression. That is larger than the gap between the
CNN and the best classical model. Published BUSI results that use random image-level splits should be read with this
in mind: with 41% of images having a copy, random splits put copies of many scans on both sides. The 10 conflicting
pairs additionally put a ceiling on achievable accuracy.

Using the corrected resampled t-test also changed the conclusions. An ordinary paired t-test on 15 folds would have
called the CNN's 0.04 lead significant; the corrected test, which accounts for the heavy overlap (75% within a repeat) between training sets
of different folds, does not.

### 10.2 Representation beats algorithm

Pretrained ImageNet features, even with no training on ultrasound, were far more useful than hand-designed texture
descriptors, and the gain applied to every model family. Once the representation was good, the choice of classifier
mattered little: a regularised logistic regression (under a second per fold) was within 0.02 of every other
classical model. This is a practical lesson for small medical datasets: spend effort on features, data quality and
evaluation before model selection.

### 10.3 Why the CNN is not clearly better

Fine-tuning adapts the features to ultrasound, which improved malignant recall and AUC. But with roughly 535 training
images per fold (after holding out the early-stopping split) and ~11 million parameters, the network is heavily
data-limited, just like the classical models (§9.4). The CNN was also disadvantaged in one respect: it trains on 6/7 of
each training part, while the classical models refit on all of it. Its lead over frozen features might grow with more
data, better hyperparameters, or an ensemble over folds.

### 10.4 Clinical perspective

For a screening-type use, sensitivity to malignancy is the priority. The CNN's malignant recall of 0.84 at a
specificity of 0.87 is the best operating point among our systems, but it still misses about one malignant case in
six, and its probabilities are over-confident. No system here is close to clinical usefulness, and the absence of an
external test set means we cannot say how any of them would behave on another scanner.

### 10.5 Relation to the course

| Lecture | What the project demonstrated |
| :-- | :-- |
| W3 | EDA revealed imbalance, size shortcuts and duplicates; PCA shows 32–64 components suffice |
| W4 | Class-weighted logistic regression is a strong, well-regularised, fast baseline |
| W5 | Nested CV, repeated folds, bootstrap intervals and corrected tests; learning curves diagnose high variance |
| W6 | Ensembles reduce tree variance but don't beat linear models here; k-means finds no class structure |
| W7 | Transfer learning: frozen features vs fine-tuning; MLP; Grad-CAM for interpretability |

---

## 11. Limitations and threats to validity

**Data**

- **One small dataset from one hospital**, no external test set. The numbers say nothing about other scanners,
  presets or populations.
- **No patient IDs** in BUSI. The duplicate threshold was set by eye on a sample of pairs; similar but distinct scans
  of the same patient may still fall on both sides of a split, so some optimistic bias may remain.
- **Label noise**: at least 10 scans carry two different labels; there may be more that the duplicate check cannot
  reveal.
- **Shortcuts**: image size/aspect ratio (measurably predictive for tree models) and burned-in text and calipers
  (visible in Grad-CAM maps). A resized-image model can partly exploit both.

**Method**

- **Small hyperparameter grids**, and the CNN was configured by hand with a single setting rather than tuned by a
  nested search; its comparison is therefore "a reasonable CNN" vs "tuned classical models".
- **The CNN used less training data** than the classical models (6/7 of each training part, the rest for early
  stopping).
- **Learning curves** use an ungrouped `StratifiedKFold` for their inner tuning and ungrouped subsampling; the
  held-out outer fold is still duplicate-free, so the held-out scores are valid, but hyperparameter choice inside the
  curve may be slightly optimistic.
- **Bootstrap intervals** are computed from repeat 0's out-of-fold predictions only and resample images, not duplicate
  groups, so they are somewhat narrow.
- **Multiple comparisons**: 26 paired tests are reported without correction. The main conclusions do not depend on
  this (the significant results have p < 0.002; the key non-significant one has p = 0.27), but borderline values such as
  p = 0.062 should not be over-read.
- **Malignant recall differences were not tested** for significance; only macro-F1 was.
- **Grad-CAM shortcut findings are qualitative** (examples, not a systematic count), and the 5-pixel mask dilation is an
  arbitrary choice.
- Grad-CAM was computed for the 5 repeat-0 models only.

---

## 12. Future work

1. **External validation** on another breast ultrasound dataset (e.g. from a different hospital or scanner) to measure
   real generalisation.
2. **Remove shortcuts**: inpaint or mask burned-in text and calipers, and resize with padding (preserving the aspect
   ratio) instead of stretching; then re-measure the image-size baseline and the Grad-CAM shortcut rate.
3. **Count shortcuts systematically**: detect text regions automatically and measure how much Grad-CAM energy falls on
   them.
4. **Nested tuning for the CNN** (learning rate, augmentation strength, freezing depth) and **fold ensembles** or
   test-time augmentation.
5. **Stronger backbones** pretrained on medical images (e.g. RadImageNet) or self-supervised on ultrasound.
6. **Use the masks**: lesion-cropped classification or multi-task segmentation + classification, which should reduce
   reliance on context.
7. **Calibrate** the CNN (temperature scaling) and choose a decision threshold for a target malignant sensitivity
   (e.g. 95%), reporting the resulting specificity.
8. **Group-aware bootstrap** and a test of malignant recall differences (e.g. McNemar on pooled predictions).

---

## 13. Conclusions

1. **Evaluation design changed the numbers as much as model choice did.** 41% of BUSI images have a near-duplicate
   and 10 pairs carry conflicting labels; ignoring them inflated 1-nearest-neighbour by 0.08 macro-F1. All results here
   use duplicate-aware, nested, repeated cross-validation on folds shared by every model.
2. **Representation beats algorithm (RQ2).** Frozen ResNet18 features beat hand-crafted texture features by 0.17
   macro-F1 (p < 0.001); among models on the same good features the spread is only about 0.02.
3. **The fine-tuned CNN is the best single system (RQ1)**, with macro-F1 0.783, macro-AUC 0.931 and malignant recall
   0.84, but it is **not significantly better** than an RBF SVM on frozen features (0.744, p = 0.27), which trains in
   seconds on a CPU. The CNN's practical advantage is malignant recall (0.84 vs 0.67).
4. **Ensembles fix the decision tree but do not beat linear models (RQ4)**; **32–64 PCA components are enough (RQ3)**.
5. **The models are data-limited (high variance)**, not capacity-limited: more independent patients would help more
   than bigger models.
6. **Clusters do not match diagnoses (RQ5)**: k-means finds a mostly-normal cluster but cannot separate benign from
   malignant (ARI ≈ 0).
7. **The CNN mostly looks at the lesion when it is right, and elsewhere when it is wrong (RQ6)**, including at
   burned-in scanner text, a shortcut that would not transfer to clean images.

---

## 14. References

- Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*,
  28, 104863.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of CVPR*,
  770–778.
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE
  Transactions on Systems, Man, and Cybernetics*, 3(6), 610–621.
- Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture
  classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations
  from deep networks via gradient-based localization. *Proceedings of ICCV*, 618–626.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood
  methods. *Advances in Large Margin Classifiers*, 61–74.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9, 2579–2605.

---

## Appendices

### Appendix A. Full results table (all 25 systems)

Means over 15 outer folds. *Source: `results/tables/final_summary.csv`.*

| System | Macro-F1 ± sd | 95% CI | Bal. acc. | Acc. | Macro-AUC | Rec. N | Rec. B | Rec. M | Mal. spec. | Mal. AUC | Gap | s / fold |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| ResNet18 fine-tuned · image | 0.783 ± 0.051 | [0.747, 0.811] | 0.803 | 0.798 | 0.931 | 0.792 | 0.782 | 0.837 | 0.868 | 0.931 | 0.170 | 55.6 |
| SVM (RBF) · ResNet18 | 0.744 ± 0.045 | [0.713, 0.780] | 0.736 | 0.767 | 0.897 | 0.702 | 0.832 | 0.673 | 0.896 | 0.893 | 0.236 | 2.2 |
| Gradient boosting · ResNet18 | 0.738 ± 0.042 | [0.705, 0.773] | 0.737 | 0.760 | 0.892 | 0.720 | 0.811 | 0.679 | 0.885 | 0.886 | 0.261 | 125.3 |
| MLP · ResNet18 | 0.735 ± 0.046 | [0.708, 0.775] | 0.737 | 0.762 | 0.893 | 0.709 | 0.815 | 0.686 | 0.894 | 0.888 | 0.230 | 2.6 |
| Logistic regression · ResNet18 | 0.727 ± 0.044 | [0.705, 0.771] | 0.753 | 0.742 | 0.892 | 0.795 | 0.729 | 0.735 | 0.853 | 0.880 | 0.214 | 0.6 |
| SVM (linear) · ResNet18 | 0.722 ± 0.058 | [0.703, 0.773] | 0.720 | 0.745 | 0.880 | 0.715 | 0.802 | 0.644 | 0.885 | 0.865 | 0.209 | 0.8 |
| Random forest · ResNet18 | 0.721 ± 0.037 | [0.684, 0.751] | 0.727 | 0.739 | 0.885 | 0.745 | 0.776 | 0.659 | 0.865 | 0.876 | 0.273 | 11.4 |
| k-NN · ResNet18 | 0.677 ± 0.039 | [0.636, 0.706] | 0.714 | 0.697 | 0.862 | 0.815 | 0.689 | 0.640 | 0.860 | 0.849 | 0.322 | 0.4 |
| Decision tree · ResNet18 | 0.586 ± 0.051 | [0.556, 0.632] | 0.613 | 0.612 | 0.735 | 0.626 | 0.613 | 0.602 | 0.770 | 0.714 | 0.250 | 0.8 |
| Logistic regression · hand-crafted | 0.578 ± 0.035 | [0.531, 0.604] | 0.619 | 0.594 | 0.777 | 0.614 | 0.531 | 0.713 | 0.780 | 0.800 | 0.083 | 0.3 |
| SVM (RBF) · hand-crafted | 0.539 ± 0.043 | [0.521, 0.599] | 0.528 | 0.642 | 0.760 | 0.220 | 0.817 | 0.546 | 0.885 | 0.808 | 0.262 | 0.5 |
| Random forest · hand-crafted | 0.536 ± 0.044 | [0.494, 0.567] | 0.538 | 0.610 | 0.720 | 0.273 | 0.697 | 0.643 | 0.837 | 0.800 | 0.448 | 3.3 |
| Gradient boosting · hand-crafted | 0.527 ± 0.049 | [0.504, 0.578] | 0.528 | 0.608 | 0.714 | 0.256 | 0.711 | 0.616 | 0.843 | 0.789 | 0.468 | 5.9 |
| SVM (linear) · hand-crafted | 0.522 ± 0.034 | [0.473, 0.549] | 0.514 | 0.644 | 0.759 | 0.178 | 0.849 | 0.514 | 0.891 | 0.798 | 0.071 | 0.3 |
| MLP · hand-crafted | 0.487 ± 0.067 | [0.455, 0.525] | 0.496 | 0.626 | 0.735 | 0.128 | 0.816 | 0.544 | 0.873 | 0.791 | 0.178 | 1.2 |
| k-NN · hand-crafted | 0.465 ± 0.046 | [0.419, 0.484] | 0.464 | 0.590 | 0.680 | 0.130 | 0.784 | 0.476 | 0.885 | 0.761 | 0.339 | 0.1 |
| Gradient boosting · size only | 0.459 ± 0.026 | [0.423, 0.497] | 0.484 | 0.490 | 0.665 | 0.428 | 0.484 | 0.540 | 0.744 | 0.694 | 0.282 | 2.1 |
| Random forest · size only | 0.454 ± 0.026 | [0.417, 0.494] | 0.479 | 0.486 | 0.670 | 0.417 | 0.481 | 0.540 | 0.737 | 0.703 | 0.302 | 2.2 |
| Decision tree · hand-crafted | 0.442 ± 0.043 | [0.410, 0.478] | 0.452 | 0.497 | 0.616 | 0.284 | 0.549 | 0.524 | 0.784 | 0.696 | 0.332 | 0.2 |
| k-NN · size only | 0.430 ± 0.033 | [0.387, 0.464] | 0.431 | 0.515 | 0.626 | 0.303 | 0.677 | 0.314 | 0.844 | 0.647 | 0.334 | 0.1 |
| Decision tree · size only | 0.427 ± 0.030 | [0.387, 0.460] | 0.449 | 0.460 | 0.606 | 0.443 | 0.485 | 0.419 | 0.773 | 0.618 | 0.294 | 0.1 |
| Logistic regression · size only | 0.302 ± 0.024 | [0.279, 0.342] | 0.380 | 0.304 | 0.575 | 0.469 | 0.150 | 0.521 | 0.488 | 0.525 | 0.006 | 0.2 |
| MLP · size only | 0.286 ± 0.039 | [0.258, 0.304] | 0.352 | 0.565 | 0.597 | 0.002 | 0.966 | 0.089 | 0.970 | 0.619 | 0.012 | 0.6 |
| SVM (RBF) · size only | 0.284 ± 0.034 | [0.256, 0.304] | 0.348 | 0.558 | 0.634 | 0.010 | 0.954 | 0.081 | 0.964 | 0.638 | 0.017 | 0.4 |
| SVM (linear) · size only | 0.241 ± 0.006 | [0.232, 0.259] | 0.334 | 0.561 | 0.566 | 0.002 | 1.000 | 0.000 | 1.000 | 0.509 | 0.002 | 0.2 |

*Rec. N/B/M = recall of normal / benign / malignant. Mal. spec. = specificity of malignant vs rest. Gap = training
macro-F1 − held-out macro-F1.*

### Appendix B. Most frequently selected hyperparameters (out of 15 outer folds)

| Model | ResNet18 features | Hand-crafted features |
| :-- | :-- | :-- |
| Logistic regression | C = 0.01 (11×), C = 0.1 (4×) | C = 10 (11×), C = 1 (3×) |
| k-NN | k = 25, distance (6×); k = 15, distance (4×) | k = 9 or 5, uniform (4× each) |
| SVM (linear) | C = 0.01 (8×), C = 0.001 (5×) | C = 1 (9×), C = 0.1 (6×) |
| SVM (RBF) | C = 10, γ = scale (8×); C = 1, γ = scale (6×) | C = 10, γ = 0.01 (11×) |
| Decision tree | depth 5, leaf 10 (5×); depth 8, leaf 1 (5×) | depth 8, leaf 5 (4×); unlimited, leaf 10 (3×) |
| Random forest | √p features, leaf 1 (8×); leaf 3 (5×) | √p features, leaf 1 (7×); leaf 3 (4×) |
| Gradient boosting | lr 0.1, 7 leaves, L2 0 (4×); lr 0.03, 7 leaves, L2 1 (4×) | lr 0.03, 7 leaves, L2 1 (5×) |
| MLP | (256, 64), α = 1e-4 (5×); (256), α = 1 (4×) | (256, 64), α = 0.01 (4×); (64), α = 1e-4 (3×) |

The pattern is consistent: on the 512-dimensional deep features the searches favour **strong regularisation** (small
C, many neighbours with distance weighting, small trees); on the 39 hand-crafted features they favour weaker
regularisation (larger C). Tree ensembles consistently choose small trees (7 leaves) and √p features per split.

### Appendix C. Output files

| File | Contents |
| :-- | :-- |
| `results/tables/eda_summary.csv`, `eda_per_image.csv` | per-class and per-image EDA statistics |
| `results/tables/duplicates.csv` | all 217 near-duplicate pairs with hash distance and correlation |
| `results/tables/split_balance.csv` | class counts of every outer test fold |
| `results/tables/classical_folds.csv`, `classical_summary.csv` | per-fold metrics and chosen hyperparameters, and summary, for 24 classical systems |
| `results/tables/cnn_folds.csv`, `cnn_history.csv` | per-fold CNN metrics; per-epoch training and validation loss |
| `results/tables/pca_sweep.csv` | per-fold results of the PCA sweep |
| `results/tables/learning_curves.csv` | per-fold training and held-out scores at each training size |
| `results/tables/clustering_scores.csv`, `clustering_k3_contingency.csv` | k-means scores for k = 2…10; class × cluster table at k = 3 |
| `results/tables/gradcam_per_image.csv`, `gradcam_summary.csv` | pointing game and energy-inside per image and summarised |
| `results/tables/final_summary.csv`, `final_paired_tests.csv`, `final_binary.csv` | final comparison, significance tests, malignant-vs-rest view |
| `artifacts/busi_224.npz` | cached 224 × 224 images, masks, labels, ids, sizes, duplicate groups |
| `artifacts/splits.json` | the 15 shared outer folds |
| `artifacts/features.npz` | hand-crafted, ResNet18 and size features |
| `artifacts/oof_classical.npz`, `oof_cnn.npz` | out-of-fold class probabilities for every system and repeat |
| `artifacts/cnn_r0_f{0..4}.pt` | weights of the 5 repeat-0 CNNs (used for Grad-CAM) |
