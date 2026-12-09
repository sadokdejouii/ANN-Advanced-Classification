"""Shared robustness protocol (step 09): every member stresses their own two tuned models the same way.

Four kinds of damage, each at three levels, on the SAME 30 comparison folds as everything else (CV):

    feature_noise  Gaussian noise added to the VALIDATION features, sd = level x the feature's
                   training-fold sd (measurement error at prediction time)      levels 0.1, 0.2, 0.3
    missing        values removed completely at random in the VALIDATION fold, then filled with the
                   training median (an imputer inside the pipeline: no leakage)    levels 0.1, 0.2, 0.3
    train_size     only a stratified share of the TRAINING fold is used (smaller hospital)
                                                                                    levels 0.75, 0.5, 0.25
    label_noise    a share of TRAINING labels is flipped (diagnosis errors); validation stays clean
                                                                                    levels 0.05, 0.1, 0.2

The random damage depends only on (fold, experiment, level), never on the model, so two models (and
two members) are damaged in exactly the same way: their scores can be compared fold by fold with
paired tests.

Typical use in a member notebook::

    rob = run_robustness(lambda: make_ann(**params), "ANN Grid Search")   # cached in results/robustness/
    summary = robustness_summary(rob)
    tests_clean = drop_tests(rob)            # does each damage level lower accuracy significantly?
    tests_pair = pairwise_tests(rob)         # is one model more robust than the other?
"""
import ast

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import CV, RESULTS_DIR, SEED
from .evaluation import dev_test, slugify

EXPERIMENTS = {
    "feature_noise": [0.1, 0.2, 0.3],
    "missing": [0.1, 0.2, 0.3],
    "train_size": [0.75, 0.5, 0.25],
    "label_noise": [0.05, 0.1, 0.2],
}
EXP_LABEL = {"clean": "clean data", "feature_noise": "feature noise (sd share)", "missing": "missing values (share)",
             "train_size": "training data kept (share)", "label_noise": "flipped training labels (share)"}
ROB_DIR = RESULTS_DIR / "robustness"
_BOOKKEEPING = {"budget", "search_time_s", "trials", "population_size", "generations"}


# ----------------------------------------------------------------------------- tuned parameters
def load_params(name):
    """The tuned hyperparameters saved by a member notebook in results/<slug>_summary.csv.

    Search bookkeeping (budget, trials, search time...) is dropped and the 'mlp__' prefix of the
    grid/random searches is removed, so the result can be passed to make_ann(**params) directly.
    """
    row = pd.read_csv(RESULTS_DIR / f"{slugify(name)}_summary.csv").iloc[0]
    params = ast.literal_eval(row["params"])
    return {k.replace("mlp__", ""): v for k, v in params.items() if k not in _BOOKKEEPING}


# ----------------------------------------------------------------------------- one fold
def _rng(fold, experiment, level):
    """Same damage for every model: the seed depends only on fold, experiment and level."""
    exp_id = list(EXPERIMENTS).index(experiment) + 1 if experiment in EXPERIMENTS else 0
    return np.random.default_rng([SEED, fold, exp_id, int(round(level * 1000))])


def _scores(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "sensitivity": recall_score(y_true, y_pred, zero_division=0),
            "specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "missed_cancers": int(((y_true == 1) & (y_pred == 0)).sum())}


def _one_fold(make_model, X, y, fold, tr, va):
    """Train/score one model on one fold under every damage level (13 trainings)."""
    X_tr, X_va = X[tr], X[va]
    y_tr, y_va = y[tr], y[va]
    # The imputer does nothing on complete data; it is always there so every condition uses the same model.
    build = lambda: Pipeline([("impute", SimpleImputer(strategy="median")), ("model", clone(make_model()))])
    rows = []

    def fit_score(experiment, level, Xt, yt, Xv):
        m = build().fit(Xt, yt)
        rows.append({"experiment": experiment, "level": level, "fold": fold, **_scores(y_va, m.predict(Xv))})

    fit_score("clean", 0.0, X_tr, y_tr, X_va)
    sd = X_tr.std(axis=0)
    for level in EXPERIMENTS["feature_noise"]:
        noise = _rng(fold, "feature_noise", level).normal(0.0, 1.0, X_va.shape) * sd * level
        fit_score("feature_noise", level, X_tr, y_tr, X_va + noise)
    for level in EXPERIMENTS["missing"]:
        Xv = X_va.copy()
        Xv[_rng(fold, "missing", level).random(X_va.shape) < level] = np.nan
        fit_score("missing", level, X_tr, y_tr, Xv)
    for level in EXPERIMENTS["train_size"]:
        seed = int(_rng(fold, "train_size", level).integers(1_000_000))
        keep, _ = train_test_split(np.arange(len(y_tr)), train_size=level, stratify=y_tr, random_state=seed)
        fit_score("train_size", level, X_tr[keep], y_tr[keep], X_va)
    for level in EXPERIMENTS["label_noise"]:
        y_noisy = y_tr.copy()
        flip = _rng(fold, "label_noise", level).choice(len(y_tr), size=int(round(level * len(y_tr))), replace=False)
        y_noisy[flip] = 1 - y_noisy[flip]
        fit_score("label_noise", level, X_tr, y_noisy, X_va)
    return rows


# ----------------------------------------------------------------------------- full run
def run_robustness(make_model, name, rerun=False, n_jobs=-1):
    """All damage levels on the 30 shared folds. make_model() must return a NEW unfitted model.

    Results are cached in results/robustness/<slug>_folds.csv (one row per fold x condition, 390 rows);
    set rerun=True to recompute. Returns that DataFrame with a 'model' column.
    """
    path = ROB_DIR / f"{slugify(name)}_folds.csv"
    if path.exists() and not rerun:
        print(f"Loaded {path.relative_to(RESULTS_DIR.parent)} (set rerun=True to recompute)")
        return pd.read_csv(path)
    X_dev, _, y_dev, _ = dev_test()
    X, y = X_dev.to_numpy(dtype=float), y_dev.to_numpy()
    out = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(make_model, X, y, f, tr, va)
                                  for f, (tr, va) in enumerate(CV.split(X, y)))
    df = pd.DataFrame([r for rows in out for r in rows]).assign(model=name)
    ROB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved -> results/robustness/{slugify(name)}_folds.csv ({len(df)} rows)")
    return df


def robustness_summary(df, metric="accuracy"):
    """Mean metric (in %) per model, experiment and level, and the drop (points) versus clean data."""
    m = df.groupby(["model", "experiment", "level"])[metric].mean().mul(100).rename(metric).reset_index()
    clean = m[m.experiment == "clean"].set_index("model")[metric]
    m["drop_vs_clean"] = m[metric] - m["model"].map(clean)
    return m


# ----------------------------------------------------------------------------- statistics
def holm(pvalues):
    """Holm-Bonferroni correction (controls the chance of at least one false positive at 5%)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def _wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank test (ties split); p = 1 when the two are identical."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def drop_tests(df, metric="accuracy"):
    """For each model and damage level: is the metric lower than on clean data? (paired over 30 folds)"""
    rows = []
    for model, g in df.groupby("model"):
        clean = g[g.experiment == "clean"].sort_values("fold")[metric].to_numpy()
        for (exp, lvl), h in g[g.experiment != "clean"].groupby(["experiment", "level"]):
            v = h.sort_values("fold")[metric].to_numpy()
            rows.append({"model": model, "experiment": exp, "level": lvl,
                         "drop (pts)": 100 * (v.mean() - clean.mean()), "p": _wilcoxon(v, clean)})
    out = pd.DataFrame(rows)
    out["p (Holm)"] = np.concatenate([holm(g["p"]) for _, g in out.groupby("model", sort=False)])
    out["significant"] = out["p (Holm)"] < 0.05
    return out


def pairwise_tests(df, metric="accuracy"):
    """For each condition: do two models differ? (paired Wilcoxon over the same 30 folds, Holm over all)."""
    models = sorted(df.model.unique())
    rows = []
    for (exp, lvl), g in df.groupby(["experiment", "level"]):
        piv = g.pivot(index="fold", columns="model", values=metric)
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                rows.append({"experiment": exp, "level": lvl, "A": a, "B": b,
                             "A - B (pts)": 100 * (piv[a] - piv[b]).mean(), "p": _wilcoxon(piv[a], piv[b])})
    out = pd.DataFrame(rows)
    out["p (Holm)"] = holm(out["p"])
    out["significant"] = out["p (Holm)"] < 0.05
    return out
