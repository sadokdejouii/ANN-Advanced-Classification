"""Shared rules for the two comparisons of the project. Every member imports from here, so the
comparisons are fair: only the search method (Part 1) or only the model (Part 2) changes.

Part 1 - one ANN, six hyperparameter-search methods (Grid, Random, GP, TPE, Hyperband, genetic):
    same model (make_ann), same search space (ANN_SPACE), same budget (ANN_BUDGET trainings),
    same tuning CV (TUNE_CV, 5 folds on the dev set) and score (F1).

Part 2 - six ensembles (XGBoost, LightGBM, CatBoost, HistGB, Extra Trees, Stacking):
    same search method (Optuna TPE, ENS_TRIALS trials, seed SEED), same TUNE_CV and F1.

Both parts save their full trial history with save_trials(), so the comparison notebooks can plot
best-score-so-far curves and search times.
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from .config import RESULTS_DIR, SEED, TUNE_CV, TUNE_SCORING
from .evaluation import dev_test, slugify

# ============================================================================ Part 1: the ANN
ANN_BUDGET = 48          # number of trainings (= configurations evaluated with TUNE_CV) for every method

# The search space. Continuous ranges are used by Random / GP / TPE / Hyperband / genetic;
# the grid uses the listed levels inside the same ranges (4 x 3 x 2 x 2 = 48 = ANN_BUDGET).
ANN_SPACE = {
    "hidden_layer_sizes": {"type": "categorical", "choices": [(15,), (30,), (64,), (30, 15)]},
    "activation":         {"type": "categorical", "choices": ["logistic", "tanh", "relu"]},
    "alpha":              {"type": "log", "low": 1e-5, "high": 1e-1, "grid": [1e-4, 1e-2]},
    "learning_rate_init": {"type": "log", "low": 1e-4, "high": 1e-1, "grid": [1e-3, 1e-2]},
}


def make_ann(**params):
    """The ANN every member tunes: [-1, 1] scaling (like MATLAB) + MLP with Adam and early stopping.

    Hyperparameters not in ANN_SPACE are fixed for everyone. Use the names without prefix,
    e.g. make_ann(hidden_layer_sizes=(30,), activation="tanh", alpha=1e-3, learning_rate_init=1e-2).
    """
    mlp = MLPClassifier(solver="adam", batch_size=32, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=10, max_iter=1000, random_state=SEED)
    mlp.set_params(**params)
    return Pipeline([("scale", MinMaxScaler(feature_range=(-1, 1))), ("mlp", mlp)])


def ann_grid():
    """The ANN_SPACE grid in scikit-learn format (keys prefixed with 'mlp__')."""
    return {f"mlp__{k}": (v["choices"] if v["type"] == "categorical" else v["grid"])
            for k, v in ANN_SPACE.items()}


# ============================================================================ Part 2: ensembles
ENS_TRIALS = 50          # Optuna TPE trials for every ensemble


def tune_optuna(build, suggest, name, n_trials=ENS_TRIALS, X=None, y=None, n_jobs=-1):
    """Tune a model with Optuna TPE (seed SEED) on the dev set with TUNE_CV and F1.

    build(params) -> unfitted model; suggest(trial) -> params dict.
    Returns (study, trials DataFrame). The trials are also saved with save_trials().
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if X is None or y is None:
        X, _, y, _ = dev_test()
    rows = []

    def objective(trial):
        params = suggest(trial)
        t = time.time()
        score = cross_val_score(build(params), X, y, cv=TUNE_CV, scoring=TUNE_SCORING, n_jobs=n_jobs).mean()
        rows.append({"trial": trial.number + 1, "score": score, "time": time.time() - t, "params": str(params)})
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    trials = save_trials(name, pd.DataFrame(rows))
    return study, trials


# ============================================================================ trial history
def save_trials(name, trials):
    """Save a search history to results/search/<slug>_trials.csv.

    trials: DataFrame with at least 'score' (tuning CV F1) and 'time' (seconds), in the order the
    configurations were evaluated. Adds 'trial' and 'best_so_far' columns.
    """
    trials = trials.reset_index(drop=True).copy()
    trials["trial"] = np.arange(1, len(trials) + 1)
    trials["best_so_far"] = trials["score"].cummax()
    trials["model"] = name
    out = RESULTS_DIR / "search"
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / f"{slugify(name)}_trials.csv", index=False)
    print(f"Saved -> results/search/{slugify(name)}_trials.csv ({len(trials)} trials, "
          f"best F1 {trials['score'].max():.4f})")
    return trials
