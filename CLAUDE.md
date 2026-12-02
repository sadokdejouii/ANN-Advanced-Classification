# CLAUDE.md: Project brief for Claude Code

> Put this file at the **root of the Git repository**. Claude Code reads `CLAUDE.md` automatically.
> It explains the project, what has already been done, and what you (Claude Code) must build.

---

## 1. Context

- **Course:** Machine Learning research project, ESPRIT (classes 4CCE7 / 4CCE8). Teacher: Safouene Jebali.
- **Team:** 6 students, one shared GitHub repository.
- **Language of all deliverables:** English (report, slides, README, code comments).
- **Our project:** *Project 1: ANN & Advanced Classification*.
- **Reference paper:** Rahman et al., *"Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer"*, PeerJ Computer Science 7:e344 (2021). doi:10.7717/peerj-cs.344, https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
- **Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC), UCI id 17. The files `wdbc.data` and `wdbc.names` are provided and go in `data/`.
  - 569 rows, no header. Column 1 = ID, column 2 = diagnosis (`M` malignant / `B` benign), columns 3–32 = 30 features.
  - The 30 features are 10 nucleus measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each given as **mean** (cols 3–12), **standard error** (13–22) and **worst** (23–32).
  - Classes: 357 benign, 212 malignant (37.3% malignant). No missing values.
  - **Encoding rule for the whole project:** `y = 1` for malignant (positive class), `0` for benign. Drop the ID column.

### What the teacher requires (from the project brief)
The goal is not just to copy the paper. We must:
1. **Reproduce** the paper's method (ANN + Taguchi) and compare our numbers with the published ones.
2. **Investigate the ANN further:** depth, neurons, activation, optimizer, dropout and weight decay, and Taguchi vs Grid Search / Random Search / Optuna, plus robustness to noise, missing data and small data.
3. **Compare with Ensemble Learning (MANDATORY):** Random Forest, Bagging, AdaBoost, Gradient Boosting/XGBoost, and Stacking (possibly ANN + others).
4. **Explain the models with XAI (MANDATORY):** SHAP, LIME, permutation importance, comparing explanations across models.
5. **Contribute one original improvement** beyond the paper. Optionally, RL-based architecture search.
6. **Use proper evaluation:** accuracy, precision, recall/sensitivity, specificity, F1, confusion matrix, ROC-AUC, PR-AUC and training time, with no data leakage and fair comparisons. Every experiment must be linked to a hypothesis and interpreted.

**Roadmap:**
- **Week 10:** paper presentation and mind map (DONE).
- **Week 11:** first implementation and initial results (NOW).
- **Week 12:** advanced experiments, XAI and our contribution.
- **Week 13:** final defense.

**Final deliverables:** an English PDF report, the complete documented source code, an English PowerPoint, and a **Git repository with a README** detailed enough to reproduce every experiment. Every member must be able to explain all the code.

---

## 2. The reference paper (what we reproduce)

- **Model:** feed-forward ANN with **30 inputs → 15 hidden neurons (sigmoid) → 2 softmax outputs**, trained by gradient descent with **early stopping on a validation set**. It was built in MATLAB R2017b (`patternnet`).
- **Taguchi method:** chooses the number of hidden neurons (tested 10–20, L21 orthogonal array) and the data partition (50/25/25, 60/20/20, 70/15/15, 80/10/10 train/val/test, L4 array). The selected configuration is **15 neurons and 70/15/15**.
- **Reported results:**
  - Test accuracy 98.8% (average of 30 runs), training 98.5%, validation 98.3%.
  - Test sensitivity 99.1%, specificity 98.4%, F1 98.8%.
  - 10-fold CV: 98.5% train, 98.7% test.
  - Table 5 compares about 20 MATLAB classifiers (trees, SVMs, KNNs, bagged/boosted trees). The best of them is Coarse Gaussian SVM at 98.1%.
- **Missing details and inconsistencies** (to discuss in the report):
  - The paper gives no learning rate, momentum, normalisation or weight initialisation. We therefore use MATLAB defaults: inputs scaled to [-1, 1], early-stopping patience 6.
  - It says "31 inputs", but there are 30 features.
  - Its 399/170 split doesn't match 70/15/15.
  - The best epoch is given as 20 in one place and 26 in another.
  - There is no numeric AUC and no precision.
  - It doesn't explain how the 10-fold CV relates to the 70/15/15 split.

---

## 3. What has already been done (Week 10 + first Week 11 results)

**Week 10:** the team presented the paper. Our critique of it: single dataset, narrow tuning, no robustness tests, no XAI. Our research questions:
- Is Taguchi better than other search methods?
- Is the ANN the best classifier?
- Does ANN + ensembles help?
- Which features matter?
- How robust is the model?

**Week 11 first results** (Python / scikit-learn reproduction; code is in `starter_material/`):

| | Paper | Ours |
|---|---|---|
| Test accuracy (30 runs, 70/15/15, 15 neurons) | 98.8% | **97.2% ± 1.6** |
| Test sensitivity | 99.1% | 95.0% |
| Test specificity | 98.4% | 98.5% |
| 10-fold CV test accuracy | 98.7% | 96.5% ± 2.3 (AUC 0.993) |

- **Taguchi study** (440 trainings): the 70/15/15 split is best, as in the paper. The neuron count barely matters (S/N varies by about 0.02 dB between 10 and 20 neurons), so "15" is not a meaningful choice.
- **Model comparison** (3×10-fold CV, identical folds for all models):

| Model | Accuracy |
|---|---|
| Logistic Regression | 97.8% |
| SVM (RBF) | 97.5% |
| AdaBoost | 97.5% |
| Stacking | 96.6% |
| HistGB | 96.4% |
| Random Forest | 96.1% |
| Gradient Boosting | 96.0% |
| Bagging | 95.8% |
| **ANN (paper setup)** | **95.8%** |

  Wilcoxon tests show that LR, SVM and AdaBoost are significantly better than the ANN.
- **Key messages:**
  1. We could not reproduce 98.8%. That figure looks like a favourable split, since one test error equals 1.2 points.
  2. The main weakness is missed cancers (false negatives).
  3. WDBC is nearly linearly separable, so simple models win.
  4. Taguchi tuned an unimportant parameter.

**Code already written** (in `starter_material/`; reuse it, don't start from zero):
- `week11_scripts/`: `common.py`, `01_eda.py`, `02_taguchi_reproduction.py`, `03_baselines_cv.py` and their README. All tested and working.
- `colab_notebooks/`: 7 Colab notebooks sharing one common setup cell:
  - `01_ANN_paper_reproduction`, `02_Random_Forest`, `03_Bagging`, `04_AdaBoost` (**tested end to end, working**);
  - `05_XGBoost_Gradient_Boosting`, `06_Stacking_ANN_Ensemble` and `07_Compare_All_Models` (written, **not yet tested**).
  - The notebooks currently load data with `sklearn.datasets.load_breast_cancer` (identical data). **Change this to read `data/wdbc.data`.**
  - They currently copy the setup code into each notebook. **Replace that with imports from `src/`** (see below).
  - SVM and KNN/Decision Tree notebooks don't exist yet. **Create them.**

---

## 4. YOUR TASK: build the shared repository architecture

We are 6 people. The plan:
1. One person (the lead) uses Claude Code to create the repository skeleton and pushes it to `main`.
2. Everyone pulls it.
3. Each member adds **their own classifier** on their own branch, pushes, and merges through a Pull Request.

The architecture must make this possible **without merge conflicts**, and must guarantee that **all models are evaluated the same way**.

### 4.1 Target structure
```
wdbc-ann-ensemble/
├── CLAUDE.md                  # this file
├── README.md                  # project overview, team table, setup, how to run, Git workflow, results table
├── requirements.txt           # numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, joblib, xgboost, shap, lime, optuna
├── .gitignore                 # __pycache__, .ipynb_checkpoints, .venv, .env, *.pyc, .DS_Store
├── data/
│   ├── wdbc.data
│   ├── wdbc.names
│   └── README.md              # source, column meaning, label encoding
├── src/                       # SHARED code: changed only through reviewed PRs
│   ├── __init__.py
│   ├── config.py              # SEED=42, TEST_SIZE=0.15, CV settings, paths, feature names
│   ├── data.py                # load_wdbc() from data/wdbc.data -> X (DataFrame, named columns), y (1=M); get_splits()
│   ├── evaluation.py          # SCORING, cv_evaluate, test_evaluate, test_metrics, plot_importance, save_results
│   └── colab.py               # helper: detect Colab, clone/pull repo, set working dir, git push via token from Colab secrets
├── notebooks/
│   ├── 00_EDA.ipynb                          # shared: dataset exploration
│   ├── 01_ANN_Taguchi_reproduction.ipynb     # member 1
│   ├── 02_SVM.ipynb                          # member 2
│   ├── 03_KNN_DecisionTree.ipynb             # member 3
│   ├── 04_RandomForest_Bagging.ipynb         # member 4
│   ├── 05_AdaBoost_XGBoost.ipynb             # member 5
│   ├── 06_Stacking_ANN_Ensemble.ipynb        # member 6
│   └── 07_Compare_All_Models.ipynb           # shared: reads results/, tables, charts, Friedman + Wilcoxon tests
├── results/                   # one pair of CSVs per model: <model>_summary.csv, <model>_folds.csv
│   └── .gitkeep
├── figures/                   # one subfolder per notebook: figures/01_ann/, figures/02_svm/, ...
│   └── .gitkeep
├── reports/                   # weekly notes + final report (week11_results.md already drafted in starter_material)
└── presentations/             # slides (Week 10 deck already exists)
```

### 4.2 Shared evaluation protocol (implement in `src/`, identical for everyone)
- `SEED = 42`.
- **Held-out test set:** 15%, stratified, `random_state=42` → `X_dev` (483 samples), `X_test` (86 samples). The test set is **never** used for training or tuning, only once at the end.
- **Comparison CV:** `RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)` on `X_dev`. That gives 30 folds, **identical for every model**, which allows paired statistical tests.
- **Tuning CV:** `StratifiedKFold(5, shuffle=True, random_state=42)` on `X_dev`, scoring `f1`.
- **No leakage:** scalers always go inside a `Pipeline`.
- **Metrics:** accuracy, sensitivity (recall of class 1), specificity, precision, F1, ROC-AUC, PR-AUC, fit time, and the number of FN/FP on the test set.
- **`save_results(name, folds, test_metrics, params)`** writes `results/<slug>_summary.csv` and `results/<slug>_folds.csv` (one row per fold, with a `fold` column). Because each model writes its own files, merges never conflict.
- Port the working implementations of `cv_evaluate`, `test_evaluate`, `plot_importance` and `save_results` from `starter_material/colab_notebooks/*` (the "COMMON SETUP" cell) into `src/evaluation.py`.
- **Exception for notebook 01:** the paper-reproduction experiments (Taguchi grid and 30 random 70/15/15 runs) follow the paper's own protocol on the full dataset. Keep that code in the notebook, as it already is in `starter_material`. The tuned ANN must still go through the shared protocol.

### 4.3 Every member notebook follows the same template
1. **Header:** member name, model, how it works, key hyperparameters.
2. **Setup cell:** `from src.colab import setup; setup()`, then imports from `src`.
3. **Baseline:** default parameters → `cv_evaluate`.
4. **Model-specific experiment:**
   - ANN: Taguchi + learning curves.
   - SVM: C/gamma heatmap, linear vs RBF.
   - KNN/Tree: effect of k / depth, overfitting curve.
   - RF/Bagging: OOB vs number of trees, single vs bagged learner.
   - AdaBoost/XGB: staged accuracy, learning-rate curves, label-noise robustness.
   - Stacking: base-model diversity, meta-learner weights.
5. **Tuning** (Grid/RandomizedSearchCV with `TUNE_CV`) → `cv_evaluate` on the tuned model.
6. **`test_evaluate`** once on the held-out test set.
7. **`plot_importance`** (permutation importance plus the model's native importance). This is the start of the XAI work.
8. **`save_results(...)`**, and save figures to `figures/<nn>_<model>/`.
9. **"Your interpretation" markdown cell** with guiding questions for the report and the defense.

### 4.4 Git workflow (also write it into README.md)
**Lead, once:**
1. Create the GitHub repo and push the skeleton to `main`.
2. Add the 5 teammates as collaborators.
3. Protect `main`: require a Pull Request, with 1 approval.

**Each member:**
```bash
git clone https://github.com/<owner>/wdbc-ann-ensemble.git
cd wdbc-ann-ensemble
git checkout -b feature/<nn>-<model>-<name>      # e.g. feature/02-svm-sami
# ... work ONLY in: your notebook, results/<your model>_*, figures/<nn>_<model>/
git pull origin main                              # before each work session
git add notebooks/02_SVM.ipynb results/svm_* figures/02_svm/
git commit -m "SVM: baseline, tuning, test evaluation"
git push -u origin feature/02-svm-sami
# open a Pull Request on GitHub -> a teammate reviews -> merge into main
```

**Rules:**
- **Never commit straight to `main`.**
- **Each member only edits their own files.** Changes to `src/` need their own PR so that everyone is informed.
- **Never commit tokens or passwords.** In Colab, store the GitHub token in **Colab Secrets** (`GITHUB_TOKEN`) and read it with `google.colab.userdata`. Never write it in a notebook cell.

**Working in Colab:** `src/colab.py` `setup()` should:
1. detect Colab;
2. clone the repo (or pull it if already cloned) into `/content/wdbc-ann-ensemble`;
3. `cd` into it and add it to `sys.path`.

Also provide `push(branch, message, paths)`, which commits only the given paths and pushes using the token from Colab Secrets. Outside Colab, both functions do nothing beyond fixing `sys.path`, so the notebooks also work locally and in VS Code.

### 4.5 Definition of done for the skeleton (before the first push)
- `python -c "from src.data import load_wdbc; X,y=load_wdbc(); print(X.shape, y.sum())"` prints `(569, 30) 212`.
- Notebooks `00_EDA` and `01_ANN_Taguchi_reproduction` run end to end, write their results to `results/` and the comparison notebook `07` reads them.
- Notebooks 02–06 exist as templates with every section in place. Where the starter material already has working code (RF, Bagging, AdaBoost, XGBoost, Stacking), port it in, so each member starts from working code.
- README contains: the project summary, team/model table, setup (local and Colab), how to run, the Git workflow, the evaluation protocol, and a results table to fill in.
- Run every notebook you create (for example with `jupyter nbconvert --to notebook --execute`) and fix every error before pushing. xgboost/shap/optuna may need `pip install`.

---

## 5. Team and model assignment (fill in names)

| # | Member | Notebook / model | Branch |
|---|---|---|---|
| 1 | _name_ | 01: ANN + Taguchi (paper reproduction) | `feature/01-ann-...` |
| 2 | _name_ | 02: SVM (paper's strongest competitor, 98.1% in Table 5) | `feature/02-svm-...` |
| 3 | _name_ | 03: KNN + Decision Tree (Table 5 classifiers) | `feature/03-knn-tree-...` |
| 4 | _name_ | 04: Random Forest + Bagging | `feature/04-rf-bagging-...` |
| 5 | _name_ | 05: AdaBoost + XGBoost (boosting) | `feature/05-boosting-...` |
| 6 | _name_ | 06: Stacking (ANN + ensembles) + 07 comparison | `feature/06-stacking-...` |

---

## 6. Week 11 checklist (what the teacher expects this week)
- [ ] Dataset acquisition, exploration and preprocessing (`00_EDA`).
- [ ] Implementation of the paper's core approach (`01`).
- [ ] Initial training and evaluation results.
- [ ] First comparison: reproduced vs published results.
- [ ] Initial alternative models: each member's classifier (`02`–`06`).
- [ ] Implementation challenges and methodological limitations written down.
- [ ] Initial observations and interpretations.
- [ ] Updated research plan for Week 12.

**Week 12 plan:**
- Taguchi vs Grid Search / Random Search / Optuna.
- Deeper ANN with dropout and weight decay.
- Robustness: noise, missing values, smaller training sets.
- SHAP/LIME explanations compared between ANN and ensembles.
- Our contribution: a stacked ANN + linear/SVM model with a decision threshold tuned for higher sensitivity.
- Optional: RL-based architecture search.
- Draft of the final report.

## 7. Conventions
- Python 3.10+, scikit-learn ≥ 1.5. Fixed seeds everywhere.
- Function and variable names in English. Short comments explain *why* each step exists, because members must defend the code.
- Every figure has a title, axis labels and units, and is saved as PNG at 150 dpi.
- Don't print or commit secrets. Don't commit large binaries; `data/` is about 125 KB, which is fine.
