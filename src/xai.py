"""Shared XAI protocol (step 10): the same explainers with the same settings for every model.

    shap_explain        SHAP permutation explainer on the predicted probability of "malignant", background
                        of 50 development patients. Model-agnostic, so an ANN and a tree model are explained
                        with exactly the same method and their importances can be compared.
    permutation_scores  drop in test ROC-AUC when one feature is shuffled (20 repeats).
    group_importance    importance summed over mean / error / worst of each of the 10 nucleus measurements,
                        because those three columns are strongly correlated and share the credit.
    oof_predictions     one out-of-fold probability for every development patient (10 stratified folds,
                        seed 42, the same folds for every member): used to find the missed cancers.
    lime_explain        LIME explanation of one patient (local linear surrogate).
    compare_rankings    Spearman correlation and top-k overlap of two importance rankings.

All functions are deterministic for a given seed.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import BASE_FEATURES, CLASS_NAMES, FEATURE_NAMES, RESULTS_DIR, SEED
from .evaluation import dev_test, slugify

XAI_DIR = RESULTS_DIR / "xai"
N_BACKGROUND = 50
OOF_CV = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)


def _proba_fn(model, columns):
    return lambda X: model.predict_proba(pd.DataFrame(np.asarray(X), columns=columns))[:, 1]


def shap_explain(model, X_explain, X_background, seed=SEED):
    """SHAP values (probability scale) of a FITTED model for every row of X_explain."""
    import shap
    bg = X_background.sample(n=min(N_BACKGROUND, len(X_background)), random_state=seed)
    explainer = shap.explainers.Permutation(_proba_fn(model, X_explain.columns),
                                            shap.maskers.Independent(bg, max_samples=len(bg)),
                                            feature_names=list(X_explain.columns), seed=seed)
    return explainer(X_explain, max_evals=500, silent=True)   # about 8 feature orderings per patient


def mean_abs_shap(explanation, columns):
    """Global importance: mean |SHAP value| of each feature, sorted."""
    return pd.Series(np.abs(explanation.values).mean(axis=0), index=columns).sort_values(ascending=False)


def permutation_scores(model, X, y, seed=SEED):
    """Drop in ROC-AUC when each feature is shuffled (mean and sd over 20 repeats), sorted."""
    pi = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=20, random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"perm_mean": pi.importances_mean, "perm_sd": pi.importances_std}, index=X.columns)
            .sort_values("perm_mean", ascending=False))


def group_importance(importance):
    """Sum an importance Series over the mean / error / worst versions of each measurement."""
    base = {f: BASE_FEATURES[i % 10] for i, f in enumerate(FEATURE_NAMES)}
    return importance.groupby(importance.index.map(base)).sum().sort_values(ascending=False)


def oof_predictions(make_model, name, rerun=False):
    """Out-of-fold probability of malignancy for each of the 483 development patients (cached)."""
    path = XAI_DIR / f"{slugify(name)}_oof.csv"
    if path.exists() and not rerun:
        return pd.read_csv(path, index_col=0)
    X_dev, _, y_dev, _ = dev_test()
    proba = cross_val_predict(clone(make_model()), X_dev, y_dev, cv=OOF_CV, method="predict_proba", n_jobs=-1)[:, 1]
    out = pd.DataFrame({"y_true": y_dev, "proba": proba, "pred": (proba >= 0.5).astype(int)}, index=X_dev.index)
    XAI_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def lime_explain(model, x, X_train, num_features=8, seed=SEED):
    """LIME weights for one patient x (a Series): list of (condition, weight towards malignant)."""
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(X_train.to_numpy(), feature_names=list(X_train.columns), class_names=CLASS_NAMES,
                                     mode="classification", discretize_continuous=True, random_state=seed)
    exp = explainer.explain_instance(x.to_numpy(), lambda Z: model.predict_proba(pd.DataFrame(Z, columns=X_train.columns)),
                                     num_features=num_features, num_samples=5000)
    return exp.as_list()


def compare_rankings(a, b, k=10):
    """How much two importance Series agree: Spearman rho over all features and shared top-k features."""
    common = a.index.intersection(b.index)
    rho = spearmanr(a[common], b[common]).statistic
    top = set(a.sort_values(ascending=False).index[:k]) & set(b.sort_values(ascending=False).index[:k])
    return {"spearman_rho": float(rho), f"shared_top{k}": len(top), "shared_features": sorted(top)}


def save_importance(name, table):
    """Write results/xai/<slug>_importance.csv (one row per feature)."""
    XAI_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(XAI_DIR / f"{slugify(name)}_importance.csv")
    print(f"Saved -> results/xai/{slugify(name)}_importance.csv")
