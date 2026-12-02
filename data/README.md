# Data

This project uses the **Wisconsin Breast Cancer Diagnostic dataset (WBCD)**.

No raw data file is distributed in this repository, because the dataset is
publicly available and is loaded directly from scikit-learn at runtime:

```python
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)   # 569 samples, 30 features
```

- **Samples:** 569 (357 benign, 212 malignant)
- **Features:** 30 real-valued features computed from digitised images of fine-needle
  aspirates (mean, standard error and "worst" of radius, texture, perimeter, area,
  smoothness, compactness, concavity, concave points, symmetry, fractal dimension).
- **Task:** binary classification (benign vs malignant).

## Original source

- UCI Machine Learning Repository — *Breast Cancer Wisconsin (Diagnostic)*:
  https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- scikit-learn documentation:
  https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

## Preprocessing

Preprocessing is performed inside `src/fl_dp_rl.py`:

1. A stratified 80/20 train/test split (fixed per seed).
2. Standardisation (`StandardScaler`) fitted on the training split only.
3. For the federated runs, the training set is partitioned across 5 clients with a
   Dirichlet(α = 0.5) non-IID split.
4. A cosine-similarity graph with threshold τ = 0.85 and bounded degree d_max = 2
   is built per client for the GCN encoder.
