# Data: Wisconsin Diagnostic Breast Cancer (WDBC)

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 17 (Wolberg, Street & Mangasarian, 1995) |
| Files | `wdbc.data` (values, no header), `wdbc.names` (original description) |
| Size | 569 samples, 32 columns, about 125 KB |
| Classes | 357 benign (B), 212 malignant (M), i.e. 37.3% malignant |
| Missing values | none |

## Columns of `wdbc.data`
| Column | Content |
|---|---|
| 1 | ID number. **Dropped**: it is an identifier, not a measurement. |
| 2 | Diagnosis: `M` = malignant, `B` = benign |
| 3–12 | **mean** of 10 nucleus features |
| 13–22 | **standard error** of the same 10 features |
| 23–32 | **worst** (mean of the 3 largest values) of the same 10 features |

The 10 features are computed from a digitised image of a fine-needle aspirate of a breast mass:
radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension.

## Encoding used in the whole project
- `y = 1` → **malignant** (positive class: the class we must detect)
- `y = 0` → benign
- Feature columns are named like scikit-learn's `load_breast_cancer`:
  `mean radius`, …, `radius error`, …, `worst radius`, … (see `src/config.py`, `FEATURE_NAMES`).

Load it only through the shared function:
```python
from src.data import load_wdbc, get_splits
X, y = load_wdbc()                               # (569, 30), y.sum() == 212
X_dev, X_test, y_dev, y_test = get_splits(X, y)  # 483 / 86 samples, stratified, seed 42
```
