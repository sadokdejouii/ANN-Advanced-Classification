"""The shared evaluation protocol: identical metrics, folds, test set and output format for every model.

Typical use inside a member notebook::

    folds  = cv_evaluate(model, "SVM (tuned)")                  # 30 CV folds on X_dev
    test_m = test_evaluate(model, "SVM (tuned)", fig_dir=FIG)   # fit on X_dev, score X_test once
    plot_importance(model, "SVM (tuned)", fig_dir=FIG)          # permutation importance (XAI)
    save_results("SVM (tuned)", folds, test_m, params)          # results/svm_tuned_*.csv
"""
import re
import time
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_validate

from .config import CLASS_NAMES, CV, FIGURES_DIR, RESULTS_DIR, SEED
from .data import get_splits

# Specificity = recall of the NEGATIVE class (benign correctly called benign).
SCORING = {
    "accuracy": "accuracy",
    "sensitivity": "recall",                                   # share of cancers detected
    "specificity": make_scorer(recall_score, pos_label=0),
    "precision": "precision",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
DPI = 150


# ----------------------------------------------------------------------------- data access
@lru_cache(maxsize=1)
def _splits():
    return get_splits()


def dev_test():
    """Return (X_dev, X_test, y_dev, y_test), the shared split (cached)."""
    return _splits()


# ----------------------------------------------------------------------------- helpers
def slugify(name):
    """'Random Forest (tuned)' -> 'random_forest_tuned' (used for file names)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def figure_dir(subfolder):
    """Create and return figures/<subfolder>/, e.g. figure_dir('02_svm')."""
    d = FIGURES_DIR / subfolder
    d.mkdir(parents=True, exist_ok=True)
    return d


def savefig(fig, fig_dir, filename):
    """Save a figure as PNG at 150 dpi (project convention) if fig_dir is given."""
    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / filename, dpi=DPI, bbox_inches="tight")


# ----------------------------------------------------------------------------- cross-validation
def cv_evaluate(model, name, X=None, y=None, n_jobs=-1, verbose=True):
    """Repeated stratified 3x10-fold CV on the dev set (the 30 folds are the same for everyone).

    The model should be a Pipeline if it needs scaling: cross_validate refits the whole
    pipeline on each training fold, so the scaler never sees the validation fold (no leakage).

    Returns a DataFrame with one row per fold: every metric of SCORING + fit_time.
    """
    if X is None or y is None:
        X, _, y, _ = dev_test()
    s = cross_validate(model, X, y, cv=CV, scoring=SCORING, n_jobs=n_jobs)
    folds = pd.DataFrame({k: s[f"test_{k}"] for k in SCORING})
    folds["fit_time"] = s["fit_time"]
    if verbose:
        print(f"== {name}: 3x10-fold CV on the dev set (mean ± std) ==")
        print(folds.agg(["mean", "std"]).T.round(4).to_string())
    return folds


# ----------------------------------------------------------------------------- held-out test
def test_metrics(y_true, proba, threshold=0.5):
    """All metrics from predicted probabilities of class 1 (malignant)."""
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def test_evaluate(model, name, fig_dir=None, threshold=0.5, show=True):
    """Fit on the FULL dev set, then evaluate ONCE on the held-out test set.

    Plots the confusion matrix, ROC and precision-recall curves (saved to fig_dir if given).
    The model is fitted in place, so it can be reused afterwards (e.g. for plot_importance).
    """
    X_dev, X_test, y_dev, y_test = dev_test()
    t = time.time()
    model.fit(X_dev, y_dev)
    fit_time = time.time() - t
    proba = model.predict_proba(X_test)[:, 1]
    m = test_metrics(y_test, proba, threshold)
    m["fit_time"] = fit_time

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, (proba >= threshold).astype(int), ax=ax[0],
                                            colorbar=False, display_labels=CLASS_NAMES)
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax[1], name=name)
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax[2], name=name)
    ax[0].set_title(f"{name}: test confusion matrix")
    ax[1].set_title("ROC curve (test set)")
    ax[1].set_xlabel("False positive rate (1 - specificity)")
    ax[1].set_ylabel("True positive rate (sensitivity)")
    ax[2].set_title("Precision-recall curve (test set)")
    ax[2].set_xlabel("Recall (sensitivity)")
    ax[2].set_ylabel("Precision")
    fig.tight_layout()
    savefig(fig, fig_dir, f"test_{slugify(name)}.png")
    plt.show() if show else plt.close(fig)

    print(f"== {name}: held-out TEST set ({len(y_test)} samples) ==")
    print(pd.Series(m).round(4).to_string())
    return m


# ----------------------------------------------------------------------------- XAI (first step)
def plot_importance(model, name, native=None, top=10, fig_dir=None, native_label="model's own importance",
                    show=True):
    """Permutation importance on the test set (drop in ROC-AUC when a feature is shuffled),
    plus the model's native importance if given (e.g. feature_importances_ or |coef_|).

    The model must already be fitted (call test_evaluate first).
    Returns the permutation importances as a Series sorted from most to least important.
    """
    _, X_test, _, y_test = dev_test()
    pi = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=20,
                                random_state=SEED, n_jobs=-1)
    perm = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)

    n = 2 if native is not None else 1
    fig, ax = plt.subplots(1, n, figsize=(7 * n, 4.5))
    ax = np.atleast_1d(ax)
    perm[:top][::-1].plot.barh(ax=ax[0], color="#4C72B0")
    ax[0].set_title(f"{name}: permutation importance")
    ax[0].set_xlabel("Mean drop in test ROC-AUC")
    if native is not None:
        nat = pd.Series(np.asarray(native), index=X_test.columns).sort_values(ascending=False)
        nat[:top][::-1].plot.barh(ax=ax[1], color="#DD8452")
        ax[1].set_title(f"{name}: {native_label}")
        ax[1].set_xlabel("Importance (model-specific units)")
    fig.tight_layout()
    savefig(fig, fig_dir, f"importance_{slugify(name)}.png")
    plt.show() if show else plt.close(fig)
    return perm


# ----------------------------------------------------------------------------- results files
def save_results(name, folds, test_m, params=None):
    """Write results/<slug>_summary.csv (one row) and results/<slug>_folds.csv (30 rows).

    Each model writes its OWN files, so two members never edit the same file (no merge conflicts).
    Notebook 07 reads every *_summary.csv / *_folds.csv to build the team comparison.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    folds.assign(model=name, fold=range(len(folds))).to_csv(RESULTS_DIR / f"{slug}_folds.csv", index=False)
    row = {"model": name,
           **{f"cv_{k}": folds[k].mean() for k in SCORING},
           "cv_accuracy_std": folds["accuracy"].std(),
           "cv_sensitivity_std": folds["sensitivity"].std(),
           "cv_fit_time": folds["fit_time"].mean(),
           **{f"test_{k}": v for k, v in test_m.items()},
           "params": str(params) if params is not None else ""}
    pd.DataFrame([row]).to_csv(RESULTS_DIR / f"{slug}_summary.csv", index=False)
    print(f"Saved -> results/{slug}_summary.csv and results/{slug}_folds.csv")


def fresh(model):
    """An unfitted copy of a model (handy to evaluate the same config twice without side effects)."""
    return clone(model)
