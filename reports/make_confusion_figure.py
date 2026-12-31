"""Confusion matrices and metrics table of the final report (section 10).

Reads the out-of-fold predictions saved by notebooks 09.02-09.07 and the 30-fold summaries. Trains nothing.
Run from the repository root:  python reports/make_confusion_figure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
MODELS = {   # slug -> name in the report
    "stacking_optuna_tpe": "Stacking", "lightgbm_optuna_tpe": "LightGBM", "catboost_optuna_tpe": "CatBoost",
    "histgradientboosting_optuna_tpe": "HistGradientBoosting", "xgboost_optuna_tpe": "XGBoost",
    "extra_trees_optuna_tpe": "Extra Trees", "ann_grid_search": "ANN · Grid Search",
    "ann_optuna_tpe": "ANN · Optuna TPE", "ann_hyperband": "ANN · Hyperband", "ann_bayesian_gp": "ANN · Bayesian GP",
    "ann_random_search": "ANN · Random Search", "ann_genetic_nsga_ii": "ANN · Genetic NSGA-II",
}
rows, cms = [], {}
for slug, name in MODELS.items():
    oof = pd.read_csv(ROOT / f"results/xai/{slug}_oof.csv")
    cms[slug] = confusion_matrix(oof["y_true"], (oof["proba"] >= 0.5).astype(int))   # every patient predicted by a model that never saw them
    s = pd.read_csv(ROOT / f"results/{slug}_summary.csv").iloc[0]
    tn, fp, fn, tp = cms[slug].ravel()
    rows.append({"model": name, "precision": s.cv_precision, "sensitivity": s.cv_sensitivity, "f1": s.cv_f1,
                 "roc_auc": s.cv_roc_auc, "pr_auc": s.cv_pr_auc, "tn": tn, "fp": fp, "fn": fn, "tp": tp})
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results/comparison/metrics_and_confusion.csv", index=False)
print(table.round(4).to_string(index=False), file=sys.stdout)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
for ax, slug in zip(axes, ["ann_grid_search", "lightgbm_optuna_tpe", "stacking_optuna_tpe"]):
    ConfusionMatrixDisplay(cms[slug], display_labels=["benign", "malignant"]).plot(ax=ax, colorbar=False, cmap="Purples", text_kw={"fontsize": 15})
    ax.set_title(MODELS[slug]); ax.set_xlabel("Predicted diagnosis"); ax.set_ylabel("True diagnosis")
fig.tight_layout()
fig.savefig(ROOT / "figures/08_compare_all/confusion_matrices.png", dpi=150)
