"""Loading the WDBC data and creating the shared train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_FILE, FEATURE_NAMES, SEED, TARGET_NAME, TEST_SIZE


def load_wdbc(path=DATA_FILE):
    """Read data/wdbc.data (no header).

    Returns
    -------
    X : DataFrame (569, 30) with named feature columns
    y : Series (569,), 1 = malignant (positive class), 0 = benign
    """
    df = pd.read_csv(path, header=None, names=["id", "diagnosis"] + FEATURE_NAMES)
    X = df[FEATURE_NAMES]                     # the ID column is dropped: it carries no information
    y = (df["diagnosis"] == "M").astype(int).rename(TARGET_NAME)
    return X, y


def get_splits(X=None, y=None):
    """The ONE held-out split shared by the whole team.

    85% development set (training, tuning, CV) and 15% test set (final check only),
    stratified so both keep the 37.3% malignant share.

    Returns X_dev, X_test, y_dev, y_test  (483 and 86 samples).
    """
    if X is None or y is None:
        X, y = load_wdbc()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
