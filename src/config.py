"""Project-wide constants: seed, split sizes, CV schemes, paths and feature names.

Every notebook imports these values instead of redefining them. This is what
guarantees that all models see the same test set and the same CV folds.
"""
from pathlib import Path

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

# ----------------------------------------------------------------------------- reproducibility
SEED = 42

# ----------------------------------------------------------------------------- GitHub repository
# Used by src/colab.py (and by the first cell of every notebook) to clone the repo in Colab.
GITHUB_OWNER = "sadokdejouii"
REPO_NAME = "ANN-Advanced-Classification"
REPO_URL = f"https://github.com/{GITHUB_OWNER}/{REPO_NAME}.git"

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent   # repository root, wherever it is cloned
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "wdbc.data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# ----------------------------------------------------------------------------- evaluation protocol
TEST_SIZE = 0.15          # held-out test set: 86 of 569 samples, used ONCE at the very end

CV_SPLITS = 10            # comparison CV: 3 x 10 folds = 30 folds, identical for every model
CV_REPEATS = 3
TUNE_SPLITS = 5           # hyperparameter search CV
TUNE_SCORING = "f1"       # F1 balances missed cancers (FN) against false alarms (FP)

# Splitters are stateless: given the same data they always yield the same folds.
CV = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
TUNE_CV = StratifiedKFold(n_splits=TUNE_SPLITS, shuffle=True, random_state=SEED)

# ----------------------------------------------------------------------------- dataset description
TARGET_NAME = "malignant"   # y = 1 malignant (positive class), 0 benign
CLASS_NAMES = ["benign", "malignant"]

# 10 nucleus measurements, each reported as mean / standard error / worst (wdbc.names, section 7).
BASE_FEATURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
                 "concavity", "concave points", "symmetry", "fractal dimension"]
# Same naming as sklearn's load_breast_cancer, so results stay comparable with the Week 11 starter code.
FEATURE_NAMES = ([f"mean {f}" for f in BASE_FEATURES]       # columns 3-12
                 + [f"{f} error" for f in BASE_FEATURES]    # columns 13-22 (standard error)
                 + [f"worst {f}" for f in BASE_FEATURES])   # columns 23-32

# Published numbers from Rahman et al. (2021), used as reference lines in plots and tables.
PAPER_TEST_ACCURACY = 0.988
PAPER_BEST_TABLE5 = 0.981   # Coarse Gaussian SVM, the best competitor in the paper's Table 5
