# ANN & Ensemble Learning for Breast Cancer Classification (WDBC)

**ESPRIT, Machine Learning research project (4CCE7 / 4CCE8), Project 1: ANN & Advanced Classification.**
Teacher: Safouene Jebali.

We reproduce and extend **Rahman et al. (2021)**, *"Artificial neural network with Taguchi method for robust
classification model to improve classification accuracy of breast cancer"*, PeerJ Computer Science 7:e344,
[doi:10.7717/peerj-cs.344](https://doi.org/10.7717/peerj-cs.344).

The paper trains a 30–15–2 sigmoid ANN, chooses its configuration with the Taguchi method and reports
**98.8%** test accuracy on the Wisconsin Diagnostic Breast Cancer dataset. We:

1. **reproduce** the ANN + Taguchi method and compare our numbers with the published ones;
2. **investigate the ANN further** (depth, activation, optimiser, weight decay, Taguchi vs Grid/Random search/Optuna, robustness);
3. **compare it with ensemble learning**: Random Forest, Bagging, AdaBoost, Gradient Boosting/XGBoost, Stacking (plus SVM, k-NN, Decision Tree from the paper's Table 5);
4. **explain** the models with XAI (permutation importance, SHAP, LIME);
5. propose **one original improvement** (Week 12): a stacked ANN + linear/SVM model with a sensitivity-oriented decision threshold.

---

## Team

| # | Member | Notebook / model | Branch |
|---|---|---|---|
| 1 | _name_ | `01_ANN_Taguchi_reproduction`: ANN + Taguchi (paper reproduction) | `feature/01-ann` |
| 2 | _name_ | `02_SVM`: SVM (paper's strongest competitor, 98.1% in Table 5) | `feature/02-svm` |
| 3 | _name_ | `03_KNN_DecisionTree`: k-NN + Decision Tree | `feature/03-knn-tree` |
| 4 | _name_ | `04_RandomForest_Bagging`: Random Forest + Bagging | `feature/04-rf-bagging` |
| 5 | _name_ | `05_AdaBoost_XGBoost`: AdaBoost + Gradient Boosting / XGBoost | `feature/05-boosting` |
| 6 | _name_ | `06_Stacking_ANN_Ensemble` + `07_Compare_All_Models` | `feature/06-stacking`, then `feature/07-compare` |

`00_EDA` is shared by the whole team and lives on `main`. Each member branch already contains a **working first version**
of its notebook (run end to end, with results and figures): start from it, improve it, fill in the interpretation, then open a PR.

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
│   └── colab.py           # setup() and push() for Google Colab (no-ops elsewhere)
├── notebooks/             # 00_EDA, 01–06 (one per member), 07_Compare_All_Models
├── results/               # <model>_summary.csv + <model>_folds.csv per model; extra tables in subfolders
├── figures/               # one subfolder per notebook: 00_eda/, 01_ann/, 02_svm/, ...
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
   push("feature/02-svm-sami", "SVM: tuning and test results",
        ["results/svm_tuned_summary.csv", "results/svm_tuned_folds.csv", "figures/02_svm"])
   ```
   The notebook itself is not inside the cloned folder: save it with **File → Save a copy in GitHub**,
   choosing your branch and the path `notebooks/02_SVM.ipynb`.

> **Never write a token or password in a notebook cell.** Use Colab Secrets only.

---

## How to run

Run the notebooks in this order. Each one is self-contained and can be run with *Run all*.

| Order | Notebook | Output |
|---|---|---|
| 1 | `00_EDA.ipynb` | `results/eda/`, `figures/00_eda/` |
| 2 | `01_ANN_Taguchi_reproduction.ipynb` | `results/ann_reproduction/`, `results/ann_*`, `figures/01_ann/` |
| 3 | `02_SVM` … `06_Stacking_ANN_Ensemble` (any order) | `results/<model>_*`, `figures/<nn>_<model>/` |
| 4 | `07_Compare_All_Models.ipynb` | `results/comparison/`, `figures/07_comparison/` |

To execute a notebook from the command line (this is how the skeleton was tested):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_SVM.ipynb
```
Approximate run times on a laptop: `01` ≈ 5 min (Taguchi grid), `06` ≈ 5 min, the others 1–3 min.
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

**Exception:** notebook `01` also reproduces the paper with the paper's own protocol (random 70/15/15 partitions of the
whole dataset, Taguchi grid, 30 runs, 10-fold CV). Those tables go to `results/ann_reproduction/`. The ANN that enters the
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
git checkout feature/02-svm          # your branch (already exists, with your notebook in it)
git pull origin main                 # at the start of every work session: get the latest shared code
# ... work ONLY in: your notebook, results/<your model>_*, figures/<nn>_<model>/
git add notebooks/02_SVM.ipynb results/svm_* figures/02_svm/
git commit -m "SVM: tuning, test evaluation, interpretation"
git push                             # pushes to origin/feature/02-svm
# On GitHub: Pull requests -> New pull request -> base: main, compare: feature/02-svm
#            -> a teammate reviews -> Merge
```

### Order of the merges
1. `main` holds the shared base: `src/`, `data/`, `00_EDA`, README, reports, slides.
2. Members 1–6 merge `feature/01-ann` … `feature/06-stacking` into `main` (any order; they never touch the same files).
3. Member 6 then updates `feature/07-compare` from `main` (`git checkout feature/07-compare && git merge origin/main`),
   reruns `07_Compare_All_Models` so it reads **everyone's final results**, and merges it last.
4. Everyone runs `git checkout main && git pull` to get the final version.

### Rules
- **Never commit directly to `main`.** Everything goes through a Pull Request with one review.
- **Only edit your own files.** Changes to `src/` (the shared protocol) need their own PR so everyone is informed.
- **Never commit tokens or passwords.** In Colab, use Secrets (`GITHUB_TOKEN`).
- Pull `main` before you start working. If `src/` changed, rerun your notebook so your results use the current protocol.

---

## Results

Shared protocol: 3×10-fold CV on the dev set (mean ± std) and a single evaluation on the 86-sample held-out test set.
Full table: `results/comparison/leaderboard.csv` (generated by notebook `07`).

<!-- RESULTS_TABLE_START -->
| Model | CV accuracy | CV sensitivity | CV specificity | CV ROC-AUC | Test accuracy | Test FN | Fit time (s) |
|---|---|---|---|---|---|---|---|
| _filled in after notebook `07` is merged_ | | | | | | | |

*The first run of every notebook (Week 11) is summarised in `reports/week11_results.md`.*
<!-- RESULTS_TABLE_END -->

**Paper reproduction (paper protocol, notebook `01`, 30 random 70/15/15 splits, 15 neurons):**

| | Paper | Ours (mean ± std) |
|---|---|---|
| Train accuracy | 98.5% | 98.4% ± 0.8 |
| Validation accuracy | 98.3% | 97.0% ± 1.6 |
| **Test accuracy** | **98.8%** | **97.2% ± 1.6** |
| Test sensitivity | 99.1% | 95.0% ± 3.2 |
| Test specificity | 98.4% | 98.5% ± 1.6 |

Source: `results/ann_reproduction/reproduction_vs_paper.csv` (on branch `feature/01-ann` until it is merged).

---

## Roadmap
- **Week 10:** paper presentation and mind map. *(done)*
- **Week 11:** first implementation and initial results. *(this skeleton + notebooks 00–07)*
- **Week 12:** Taguchi vs Grid / Random / Optuna; deeper ANN with dropout and weight decay; robustness (noise, missing values,
  small training sets); SHAP/LIME across models; our contribution (stacked ANN + linear/SVM, threshold tuned for sensitivity);
  optional RL-based architecture search.
- **Week 13:** final defense (English report, slides, this repository).

## Reference
Rahman et al. (2021). Artificial neural network with Taguchi method for robust classification model to improve
classification accuracy of breast cancer. *PeerJ Computer Science*, 7, e344. doi:10.7717/peerj-cs.344.
Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
