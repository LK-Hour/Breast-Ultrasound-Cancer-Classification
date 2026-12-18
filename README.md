# Breast Ultrasound Cancer Classification

*Classical Machine Learning vs Deep Learning on the BUSI Dataset*

Machine Learning course project. Classifies breast ultrasound images from the BUSI dataset (780 images) as
**normal**, **benign** or **malignant**. Eight classical models on two feature sets (plus an image-size baseline) are compared with a
fine-tuned ResNet18, all evaluated with nested, duplicate-aware cross-validation on the same folds.

- **Report:** [`docs/report.md`](docs/report.md) (also `docs/report.docx`): methods and every result.
- **Notebook:** [`notebooks/busi_classification.ipynb`](notebooks/busi_classification.ipynb): walks through every table and figure (~20 s).
- **Proposal:** [`docs/proposal.md`](docs/proposal.md) (also `docs/proposal.docx`).

## Project structure

```
project/
├── README.md
├── pyproject.toml, uv.lock     dependencies (uv; PyTorch CUDA 12.4 build)
├── data/BUSI/                  the dataset: normal/, benign/, malignant/ with *_mask*.png lesion masks (not in git)
├── busi_ml/                    the Python package
│   ├── data.py                 loading, near-duplicate detection, the shared CV splits
│   ├── features.py             hand-crafted features (intensity, GLCM, LBP) and frozen ResNet18 features
│   ├── models.py               the scikit-learn pipelines and their hyperparameter grids
│   ├── evaluation.py           metrics, nested CV, bootstrap intervals, corrected resampled t-test
│   └── cnn.py                  ResNet18 fine-tuning and Grad-CAM
├── scripts/                    run in order; each writes to results/ and artifacts/
│   ├── 01_prepare_data.py          EDA, duplicate check, splits                   (~1 min)
│   ├── 02_extract_features.py      hand-crafted + ResNet18 features               (~1-2 min)
│   ├── 03_compare_classical_models.py  8 models × 3 feature sets, nested CV       (~30 min)
│   ├── 04_pca_and_learning_curves.py   PCA sweep and learning curves            (~15-25 min)
│   ├── 05_finetune_cnn.py          ResNet18 fine-tuned on the same 15 folds       (~15 min on a GTX 1650)
│   ├── 06_clustering.py            k-means, elbow, silhouette, ARI, t-SNE         (~1 min)
│   ├── 07_gradcam_error_analysis.py  does the CNN look at the lesion?            (~2 min)
│   ├── 08_final_comparison.py      final tables, paired tests, figures            (seconds)
│   └── run_all.sh
├── notebooks/busi_classification.ipynb   walk-through of every result
├── docs/                       proposal and report (.md and .docx)
├── results/tables/, results/figures/
└── artifacts/                  cached arrays, features, out-of-fold predictions, CNN weights
```

## Quick start

```bash
uv sync
./scripts/run_all.sh            # or run the scripts one by one: uv run python scripts/01_prepare_data.py
```

`BUSI_JOBS` sets how many CPU processes the grid searches use (default 8).

## Evaluation design (why the numbers can be trusted)

- **Same folds for every model.** 5-fold stratified cross-validation repeated 3 times (15 outer folds), fixed once in
  `artifacts/splits.json`, so any two models can be compared fold by fold.
- **Near-duplicates stay together.** Images whose perceptual hashes and pixel correlation say they are the same
  scan are put in one group, and a group never spans training and test (`StratifiedGroupKFold`).
- **Nested CV.** Hyperparameters are chosen by a grid search with 3 inner folds on the training part only; the test
  fold is used once, for the final score.
- **No fitting on test data.** Scaling and PCA are inside the scikit-learn `Pipeline`; the feature extractors use no
  labels.
- **Imbalance.** Macro-F1 is the main metric; class weights are used; malignant recall is reported separately.
- **Honest comparisons.** 95% bootstrap intervals and the Nadeau-Bengio corrected resampled t-test, which accounts
  for the overlap between training sets of different folds.

## Dataset

Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images.
*Data in Brief*, 28, 104863. 780 images (437 benign, 210 malignant, 133 normal) from 600 women, Baheya Hospital, Cairo.

This is a course project, not a diagnostic tool.
