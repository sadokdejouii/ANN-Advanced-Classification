# ANN & Ensemble Learning for Breast Cancer Classification (WDBC)

**ESPRIT, Machine Learning research project (4CCE7 / 4CCE8), Project 1: ANN & Advanced Classification.**
Teacher: Safouene Jebali.

We reproduce and extend **Rahman et al. (2021)**, *"Artificial neural network with Taguchi method for robust
classification model to improve classification accuracy of breast cancer"*, PeerJ Computer Science 7:e344,
[doi:10.7717/peerj-cs.344](https://doi.org/10.7717/peerj-cs.344).

The paper trains a 30–15–2 sigmoid ANN, chooses its configuration with the Taguchi method and reports
**98.8%** test accuracy on the Wisconsin Diagnostic Breast Cancer dataset. We:

1. **reproduce** the ANN + Taguchi method and compare our numbers with the published ones;
2. **compare six hyperparameter-search methods** for the ANN against the paper's Taguchi method (Grid, Random, Gaussian-process Bayesian, Optuna TPE, Hyperband, genetic);
3. **compare it with ensemble learning**: XGBoost, LightGBM, CatBoost, HistGradientBoosting, Extra Trees and Stacking, all tuned the same way;
4. **explain** the models with XAI (permutation importance, SHAP, LIME);
5. propose **one original improvement** (Week 12): a stacked ANN + linear/SVM model with a sensitivity-oriented decision threshold.

---

## Team and plan

**Part 0 (on `main`):** `00_EDA` (dataset exploration) and `01_ANN_Taguchi_reproduction` (faithful copy of the paper:
MATLAB `patternnet` rebuilt in `src/patternnet.py`, Taguchi study, 30 runs, 10-fold CV).

**Part 1: one ANN, six hyperparameter-search methods** (same search space, same budget of 48 trainings, compared with the
paper's Taguchi ANN). **Part 2: six ensemble methods**, all tuned the same way (Optuna TPE, 50 trials). Each member does one of each. Notebooks: `0X.1_ANN_<Method>.ipynb` (Part 1) and `0X.2_<Ensemble>.ipynb` (Part 2), where 0X = member number + 1 (member 1 → `02.1_ANN_GridSearch`, `02.2_XGBoost`; member 2 → `03.1_ANN_RandomSearch`, `03.2_LightGBM`; … member 6 → `07.1`, `07.2`):

| # | Member | Part 1: ANN tuned with | Part 2: ensemble | Branch |
|---|---|---|---|---|
| 1 | Mohamed Sadek Déjoui | Grid Search | XGBoost | `sadek` |
| 2 | Mohamed Merhbene | Random Search | LightGBM | `mohamed` |
| 3 | Melek Ben Rejeb | Bayesian optimisation (Gaussian process) | CatBoost | `melek` |
| 4 | Ahmed Amine Habouba | Optuna TPE | HistGradientBoosting | `habouba` |
| 5 | Imen Goutali | Hyperband / Successive Halving | Extra Trees | `imen` |
| 6 | Ahd Ben Abdlh | Genetic algorithm (NSGA-II) | Stacking | `ahd` |

---

## Repository structure

```
ANN-Advanced-Classification/
├── CLAUDE.md              # project brief (context for Claude Code)
├── README.md              # this file
├── requirements.txt
├── data/                  # wdbc.data, wdbc.names, README.md (columns, label encoding)
├── src/                   # SHARED code: changed only through a dedicated, reviewed PR
│   ├── config.py          # SEED, TEST_SIZE, CV / TUNE_CV, paths, feature names, repo URL
│   ├── data.py            # load_wdbc(), get_splits()
│   ├── evaluation.py      # SCORING, cv_evaluate, test_evaluate, test_metrics, plot_importance, save_results
│   ├── patternnet.py      # NumPy copy of MATLAB patternnet (tansig, softmax, trainscg, dividerand, max_fail 6)
│   ├── rl_nas.py          # RL architecture search: PyTorch MLP with dropout, REINFORCE controller, random-search baseline
│   └── colab.py           # setup() and push() for Google Colab (no-ops elsewhere)
├── notebooks/             # 00_EDA, 01_ANN_Taguchi_reproduction, 02.1 … 07.2 (members, Parts 1 and 2), 08_Compare_All, 09_Robustness, 10_XAI, 11_Contribution, 12_RL_NAS
├── results/               # <model>_summary.csv + <model>_folds.csv per model; extra tables in subfolders
├── figures/               # one subfolder per notebook: 00_eda/, 01_ann/, ...
├── reports/               # weekly notes (week11_results.md) and the final report
└── presentations/         # slides (Week 10 paper presentation)
```

---

## Setup

### Option A: local (VS Code / Jupyter)
Python 3.10+ is required.
```bash
git clone https://github.com/sadokdejouii/ANN-Advanced-Classification.git
cd ANN-Advanced-Classification
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -c "from src.data import load_wdbc; X, y = load_wdbc(); print(X.shape, y.sum())"   # -> (569, 30) 212
```
Open a notebook from `notebooks/` and select the `.venv` kernel. The first cell finds the repository root by itself.

### Option B: Google Colab
1. Open the notebook with the **Open in Colab** badge at its top (or *File → Open notebook → GitHub*, paste the repo URL).
2. Run all cells. The first cell clones the repository into `/content/ANN-Advanced-Classification` (or pulls it if it is already there),
   moves into it and installs the packages Colab lacks (`lime`, `optuna`, …).
3. To push your results from Colab, create a GitHub **fine-grained token** (repository access: this repo only,
   permission *Contents: Read and write*). In Colab, open the key icon (**Secrets**), add it as `GITHUB_TOKEN`
   and enable notebook access. Optionally add `GIT_NAME` and `GIT_EMAIL`. Then, at the end of your notebook:
   ```python
   from src.colab import push
   push("<your-branch>", "ANN Random Search: results",
        ["results/<your_model>_summary.csv", "results/<your_model>_folds.csv", "figures/<your_folder>"])
   ```
   The notebook itself is not inside the cloned folder: save it with **File → Save a copy in GitHub**,
   choosing your branch and the path `notebooks/<your notebook>.ipynb`.

> **Never write a token or password in a notebook cell.** Use Colab Secrets only.

---

## How to run

Run the notebooks in this order. Each one is self-contained and can be run with *Run all*.

| Order | Notebook | Output |
|---|---|---|
| 1 | `00_EDA.ipynb` | `results/eda/`, `figures/00_eda/` |
| 2 | `01_ANN_Taguchi_reproduction.ipynb` | `results/ann_reproduction/`, `results/ann_*`, `figures/01_ann/` |
| 3 | `02.1` … `07.2` (one pair per member, any order) | `results/<model>_*`, `results/search/<model>_trials.csv`, `figures/0X.Y_<model>/` |
| 4 | `08_Compare_All.ipynb` (trains nothing, reads `results/`) | `results/comparison/`, `figures/08_compare_all/` |
| 5 | `09_Robustness.ipynb` (~7 min the first time; then reloads `results/robustness/`, set `RERUN = True` to recompute) | `results/robustness/`, `figures/09_robustness/` |
| 6 | `10_XAI.ipynb` (~2 min; SHAP values reloaded from `results/xai/`, set `RERUN = True` to recompute) | `results/xai/`, `figures/10_xai/` |
| 7 | `11_Contribution.ipynb` (~5 min the first time; then reloads `results/contribution/`, set `RERUN = True` to recompute) | `results/contribution/`, `results/sensitive_stack_*`, `figures/11_contribution/` |
| 8 | `12_RL_NAS.ipynb` (optional RL extension, needs `torch`; ~15 min on 12 cores with `RERUN = True`, ~1 min when reloading `results/rl_nas/`) | `results/rl_nas/`, `results/ann_rl_nas_reinforce_*`, `figures/12_rl_nas/` |

To execute a notebook from the command line (this is how the skeleton was tested):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_ANN_Taguchi_reproduction.ipynb
```
Approximate run times on a laptop: `00` < 1 min, `01` ≈ 1 min.
All seeds are fixed, so a rerun gives the same numbers.

---

## Shared evaluation protocol

Implemented once in `src/` and used by every notebook. **Do not redefine it in a notebook.**

| Element | Setting | Why |
|---|---|---|
| Seed | `SEED = 42` everywhere | Reproducibility |
| Label | `y = 1` malignant (positive), `0` benign | We must detect cancers |
| Held-out test set | 15%, stratified, `random_state=42` → `X_dev` 483 / `X_test` 86 | Final, unbiased check, used **once** (`test_evaluate`) |
| Comparison CV | `RepeatedStratifiedKFold(10 splits, 3 repeats, random_state=42)` on `X_dev` → 30 folds | Same folds for every model → paired tests (Wilcoxon, Friedman) |
| Tuning CV | `StratifiedKFold(5, shuffle=True, random_state=42)` on `X_dev`, scoring `f1` | Hyperparameter search never touches the test set |
| Leakage | Scalers always inside a `Pipeline` | Scaling statistics come from training folds only |
| Metrics | accuracy, sensitivity, specificity, precision, F1, ROC-AUC, PR-AUC, fit time, test FN/FP | Accuracy alone hides missed cancers |
| Output | `save_results()` → `results/<slug>_summary.csv` (1 row) and `results/<slug>_folds.csv` (30 rows, `fold` column) | One file pair per model → no merge conflicts |

**Exception:** notebook `01` also reproduces the paper with the paper's own protocol (random partitions of the
whole dataset: 399/170 split, Taguchi grid, 30 runs, 10-fold CV). Those tables go to `results/ann_reproduction/`. The ANN that enters the
team comparison still follows the shared protocol.

### Template of every member notebook
1. Header: member, model, how it works, key hyperparameters
2. Setup cell (`from src.colab import setup; setup()`), imports from `src`
3. Baseline with default parameters → `cv_evaluate`
4. Model-specific experiment, each linked to a hypothesis
5. Tuning (`GridSearchCV` / `RandomizedSearchCV` with `TUNE_CV`) → `cv_evaluate` of the tuned model
6. `test_evaluate` once on the held-out test set
7. `plot_importance` (permutation + native importance), the first XAI step
8. `save_results(...)`; figures go to `figures/<nn>_<model>/`
9. "Your interpretation" cell, to fill in for the report and the defense

---

## Git workflow

### Lead (once)
1. Create the GitHub repository `ANN-Advanced-Classification`, then push this skeleton to `main`.
2. *Settings → Collaborators*: add the 5 teammates.
3. *Settings → Branches → Add rule* for `main`: **Require a pull request before merging**, **1 approval**.

### Each member
```bash
git clone https://github.com/sadokdejouii/ANN-Advanced-Classification.git
cd ANN-Advanced-Classification
git checkout <your-branch>
git pull origin main                 # at the start of every work session: get the latest shared code
# ... work ONLY in: your notebook, results/<your model>_*, figures/<nn>_<model>/
git add notebooks/<your notebook>.ipynb results/<your_model>_* figures/<your folder>/
git commit -m "ANN Random Search: tuning and results"
git push -u origin <your-branch>
# On GitHub: Pull requests -> New pull request -> base: main, compare: <your-branch>
#            -> a teammate reviews -> Merge
```

### Order of the merges
1. `main` holds the shared base: `src/`, `data/`, `00_EDA`, `01_ANN_Taguchi_reproduction`, README, reports, slides.
2. Each member merges their branch into `main` (any order; they never touch the same files).
3. The comparison notebooks (Part 1: search methods, Part 2: ensembles) are run last, after `git pull` on `main`, so they read everyone's results.

### Rules
- **Never commit directly to `main`.** Everything goes through a Pull Request with one review.
- **Only edit your own files.** Changes to `src/` (the shared protocol) need their own PR so everyone is informed.
- **Never commit tokens or passwords.** In Colab, use Secrets (`GITHUB_TOKEN`).
- Pull `main` before you start working. If `src/` changed, rerun your notebook so your results use the current protocol.

---

## Results

Shared protocol: 3×10-fold CV on the dev set (mean ± std) and a single evaluation on the 86-sample held-out test set.


<!-- RESULTS_TABLE_START -->
| Part | Model | Tuned with | CV accuracy | CV sensitivity | CV specificity | CV F1 | CV ROC-AUC | Test accuracy | Test FN | Fit time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ANN · Grid Search | Grid Search | 96.28% ± 2.2 | 92.78% | 98.35% | 0.9485 | 0.9887 | 97.67% | 2 | 0.096 |
| 1 | ANN · Optuna TPE | Optuna TPE | 96.28% ± 2.0 | 92.22% | 98.68% | 0.9482 | 0.9893 | 100.00% | 0 | 0.277 |
| 1 | ANN · Hyperband | Hyperband | 96.21% ± 2.0 | 92.59% | 98.35% | 0.9475 | 0.9887 | 95.35% | 4 | 0.241 |
| 1 | ANN · Taguchi (paper) | Taguchi | 96.00% ± 2.7 | 92.59% | 98.03% | 0.9450 | 0.9893 | 100.00% | 0 | 0.065 |
| 1 | ANN · Bayesian GP | Bayesian GP | 95.80% ± 2.0 | 91.48% | 98.35% | 0.9412 | 0.9883 | 100.00% | 0 | 0.306 |
| 1 | ANN · Random Search | Random Search | 95.52% ± 2.4 | 92.04% | 97.59% | 0.9383 | 0.9897 | 98.84% | 1 | 0.034 |
| 1 | ANN · Genetic NSGA-II | Genetic NSGA-II | 95.45% ± 2.4 | 91.67% | 97.69% | 0.9371 | 0.9883 | 100.00% | 0 | 0.463 |
| 2 | Stacking | Optuna TPE | 97.52% ± 2.1 | 95.56% | 98.68% | 0.9661 | 0.9940 | 100.00% | 0 | 8.042 |
| 2 | LightGBM | Optuna TPE | 96.83% ± 2.3 | 94.44% | 98.24% | 0.9564 | 0.9939 | 98.84% | 1 | 0.011 |
| 2 | CatBoost | Optuna TPE | 96.83% ± 2.1 | 93.89% | 98.57% | 0.9563 | 0.9941 | 100.00% | 0 | 3.041 |
| 2 | HistGradientBoosting | Optuna TPE | 96.49% ± 2.4 | 93.15% | 98.47% | 0.9511 | 0.9939 | 98.84% | 1 | 0.471 |
| 2 | XGBoost | Optuna TPE | 96.14% ± 2.5 | 93.33% | 97.80% | 0.9473 | 0.9906 | 100.00% | 0 | 0.120 |
| 2 | Extra Trees | Optuna TPE | 95.86% ± 3.3 | 95.19% | 96.27% | 0.9451 | 0.9905 | 98.84% | 1 | 4.325 |

**Part 1 (is Taguchi better?):** no ANN is significantly different from another (Friedman p = 0.13; every Wilcoxon vs Taguchi has Holm p = 1.0).
The 7 ANNs lie within 0.83 points of accuracy. Tuning activation, depth, L2 and learning rate did not beat the paper's 15-neuron network,
and Taguchi did not beat the modern search methods either: on WDBC the ANN is at its ceiling whatever the search method.
**Part 2 (does the ANN beat ensembles?):** no. Friedman p = 0.004, so the models differ; Stacking is best (97.5%, sensitivity 95.6%),
+1.2 points over the best ANN (Wilcoxon p = 0.013, but Holm p = 0.32, not significant after correction). Stacking is also ~80× slower to train (8 s vs 0.1 s per fit).
Details, figures and tests: `notebooks/08_Compare_All.ipynb`, `results/comparison/`.
<!-- RESULTS_TABLE_END -->

**Robustness (notebook `09`, same 30 folds; accuracy drop in points vs clean data, at the worst level of each test):**

| Model | Clean accuracy | Feature noise 30% | Missing values 30% | Training size 25% | Label noise 20% |
|---|---|---|---|---|---|
| ANN · Grid Search | 96.28% | −0.90 | −2.98 | −2.56 | −2.07 |
| Stacking | **97.52%** | −1.38 | −2.13 | −1.17 | −2.34 |
| LightGBM | 96.83% | −1.86 | −2.14 | **−34.10** | **−10.35** |

Stacking is the most accurate model in every damaged condition. The ANN and Stacking degrade at the same rate (no
difference significant after Holm). LightGBM collapses with little data or noisy labels: its tuned `min_child_samples = 46`
cannot be satisfied with ~109 training patients, so it predicts "benign" for everyone. Hyperparameters tuned on the full
dataset do not transfer to a smaller one.

**Explainability (notebook `10`, SHAP permutation explainer + LIME, same settings for both models):**

| Question | ANN · Grid Search | Stacking |
|---|---|---|
| Top 5 features (mean \|SHAP\|, test set) | worst concave points, worst perimeter, mean concave points, worst radius, worst texture | mean concave points, mean concavity, worst radius, worst perimeter, worst texture |
| Missed cancers (out-of-fold, 180 malignant dev patients) | 15 | 8 (all 8 also missed by the ANN) |
| Missed cancers still missed with threshold 0.3 | 7 (+14 false alarms) | 4 (+6 false alarms) |
| CV accuracy without perimeter & area (24 features) | 96.28% → 95.38% (p = 0.07) | 97.52% → 97.45% (p = 0.99) |

- Both models rely on **size + concavity + texture**, but the rankings of single features differ (Spearman ρ = 0.45, 5/10 top features shared).
- Missed cancers look like benign tumours (low concavity and concave points, small size): 80% are closer to the benign median on *mean concave points*.
- **Limits:** radius, perimeter and area are 0.99 correlated. Without perimeter and area, radius takes over most of their importance and accuracy does not change significantly. Shuffling the 3 size features together costs 2.3–3.0× more than the sum of shuffling them one by one, so single-feature importances understate them. SHAP and LIME agree only partly (top-5 overlap 2.7/5), and with 10 random seeds both explainers change their top 5 (Jaccard 0.65 and 0.64). Report importance by **group of features**, not by single feature.

**Our contribution (notebook `11`): a stacked ANN + Logistic Regression + SVM with a sensitivity-oriented threshold.**
The decision threshold is chosen by maximising F2 (sensitivity counts twice as much as precision) on out-of-fold
predictions *inside* each training fold (nested, no leakage). Same 30 folds; missed cancers out of 180, false alarms out of 303:

| Model | Threshold | Sensitivity | Specificity | Missed cancers | False alarms | Fit time (s) |
|---|---|---|---|---|---|---|
| ANN · Grid Search | 0.5 | 92.78% | 98.35% | 13.0 | 5.0 | 0.16 |
| ANN · Grid Search | F2 (≈0.34) | 96.11% | 95.50% | 7.0 | 13.7 | 0.16 |
| Logistic Regression | F2 (≈0.24) | 96.30% | 94.96% | 6.7 | 15.3 | 0.04 |
| **Our stack (ANN+LR+SVM)** | **F2 (≈0.34)** | **96.67%** | **97.14%** | **6.0** | **8.7** | 2.5 |
| Stacking (07.2) | F2 (≈0.26) | 97.59% | 96.71% | 4.3 | 10.0 | 9.5 |

- Compared with the ANN at 0.5, our model misses **54% fewer cancers** (13 → 6 out of 180; sensitivity +3.9 pts, Holm p = 0.017)
  for 3.7 more false alarms (specificity −1.2 pts, not significant).
- **The threshold rule helps every model**: each one misses fewer cancers with its F2 threshold.
- **Stacking matters for specificity**: at the F2 threshold, our stack raises fewer false alarms than the ANN alone (8.7 vs 13.7) or LR alone (15.3).
- Our stack and Stacking (07.2) are statistically equivalent (all Holm p ≥ 0.77). Ours trains ~4× faster and has no tree model.
- Of the 15 cancers the ANN missed in `10_XAI`, our model catches 9. The other 6 look like benign tumours to every model.
- Test set (once, threshold 0.33): 0 missed cancers and 0 false alarms out of 86 patients (the ANN at 0.5 missed 2).

**Optional RL extension (notebook `12_RL_NAS`): REINFORCE architecture search vs random search.**
An agent chooses 6 decisions (1–4 hidden layers, units, activation, dropout, weight decay, learning rate; 1 728
architectures) and is rewarded with the 5-fold tuning F1. Same budget as Part 1 (48 trained architectures), 5 seeds each.

| | REINFORCE agent | Random search |
|---|---|---|
| Best tuning F1 (mean over 5 seeds) | 0.9563 | 0.9562 |
| Mean F1 of the sampled architectures, trials 25–48 | **0.930** | 0.851 (agent better in 5/5 seeds) |
| Architectures with F1 < 0.80 | 4.2% | 10.0% |

- The agent **learns where the good architectures are** (fewer failed networks, almost no sigmoid, no 4-layer nets),
  but it does **not find a better best architecture**: the space has the same ≈ 96% ceiling.
- Its architecture (1 layer × 16 ReLU, dropout 0.4): CV accuracy 96.15%, same as the seven Part 1 ANNs (all Holm p ≥ 0.73);
  test 100% (0 FN, 0 FP; too small a test set to rank models).
- Depth × dropout ablation on the 30 folds: 2–3 layers add +0.38 points over 1 layer (p = 0.03, best 96.84% with 3 layers
  and no dropout); **dropout never helps** (−0.38 points, p = 0.02). All effects are below one point.

**Paper reproduction (notebook `01`, paper protocol: 30 random 399/170 splits, `patternnet` with 15 neurons):**

| | Paper | Ours (mean ± std) |
|---|---|---|
| Train accuracy | 98.5% | 97.8% ± 0.8 |
| Validation accuracy | 98.3% | 97.6% ± 2.1 |
| **Test accuracy** | **98.8%** | **96.7% ± 1.4** (2 of 30 runs ≥ 98.8%) |
| Paper "sensitivity" = benign recall | 99.1% | 97.7% ± 1.7 |
| Paper "specificity" = malignant recall | 98.4% | 94.9% ± 3.1 |
| Test F1 | 98.8% | 95.4% ± 1.8 |
| 10-fold CV test accuracy | 98.7% | 96.3% ± 2.7 |

Notes: the paper's "sensitivity/specificity" are measured with *benign* as the first class (99.1% = 106/107 benign,
98.4% = 62/63 malignant on a 170-sample test set). 22 of the 30 test accuracies in the paper's Table 3 cannot be produced by a
170- or 85-sample test set. Source: `results/ann_reproduction/summary_vs_paper.csv`.

---

## Roadmap
- **Week 10:** paper presentation and mind map. *(done)*
- **Week 11:** first implementation and initial results. *(done: EDA, paper reproduction, first model comparison)*
- **Week 12:** Taguchi vs Grid / Random / Optuna; deeper ANN with dropout and weight decay; robustness (noise, missing values,
  small training sets); SHAP/LIME across models; our contribution (stacked ANN + linear/SVM, threshold tuned for sensitivity);
  optional RL-based architecture search. *(done: notebooks 02.1–12, report draft in `reports/`)*
- **Week 13:** final defense (English report, slides, this repository).

## Reference
Rahman et al. (2021). Artificial neural network with Taguchi method for robust classification model to improve
classification accuracy of breast cancer. *PeerJ Computer Science*, 7, e344. doi:10.7717/peerj-cs.344.
Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
