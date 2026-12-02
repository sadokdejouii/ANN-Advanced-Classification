# Week 11: First Implementation & Initial Results

> Draft written from the first Python reproduction (`week11_scripts`, before the shared repository existed).
> The numbers below come from that code. The same experiments now live in `notebooks/00`–`07`; update the
> tables with the values in `results/` once every member has run their notebook.

**Project 1: ANN + Taguchi for breast cancer classification (WDBC)**
Reference: Rahman et al., *PeerJ Computer Science* 7:e344 (2021), doi:10.7717/peerj-cs.344

## How to run
See the repository README: run `notebooks/00_EDA.ipynb`, `01_ANN_Taguchi_reproduction.ipynb`, then `02`–`06` and finally `07_Compare_All_Models.ipynb`.

## 1. Dataset (WDBC, UCI id 17)
- 569 samples and 30 features (10 nucleus measurements, each as mean, standard error and worst value). No missing values and no duplicate rows.
- Classes: 357 benign and 212 malignant (37.3% malignant), so the data is mildly imbalanced. That is why we report sensitivity, specificity and PR-AUC, not only accuracy.
- 15 feature pairs have |r| > 0.95. For example, radius, perimeter and area are almost the same information. This redundancy will matter for the XAI work: SHAP may split importance across correlated features.
- The most discriminative features are worst concave points, worst perimeter, mean concave points, worst radius, mean perimeter and worst area.

## 2. Reproducing the paper's method
Several training details are not reported in the paper. We filled each gap with MATLAB's `patternnet` defaults, since the authors used MATLAB R2017b:

| Detail | Paper | Our choice |
|---|---|---|
| Architecture | 30(31?)–15–2, sigmoid hidden / softmax output | 30–15–1 sigmoid (equivalent to a 2-unit softmax) |
| Training | "gradient descent" (no learning rate or momentum given) | Mini-batch SGD, learning rate 0.1, momentum 0.9, batch size 32 |
| Normalisation | not stated | Scaling to [-1, 1] (MATLAB `mapminmax` default), fitted on the training set only |
| Early stopping | on validation | Validation loss, patience 6 (MATLAB `max_fail`), weights restored from the best epoch |
| Taguchi | L21 array (neurons) and L4 array (partitions), selection by validation accuracy | Every neurons × partition cell, 10 repeats each, ranked by the larger-the-better S/N ratio |

**Taguchi study (440 trainings).** The 70/15/15 split clearly gives the best S/N, which agrees with the paper. The neuron count has almost no effect: S/N varies by only about 0.02 dB across 10–20 neurons. The best count was 18, versus 15 in the paper. In other words, the paper's choice of "15 neurons" is within noise.

**Paper configuration (70/15/15, 15 neurons, 30 runs):**

| | Paper | Ours (mean ± std) |
|---|---|---|
| Train accuracy | 98.5% | 98.4% ± 0.8 |
| Validation accuracy | 98.3% | 97.0% ± 1.6 |
| **Test accuracy** | **98.8%** | **97.2% ± 1.6** |
| Test sensitivity | 99.1% | 95.0% ± 3.2 |
| Test specificity | 98.4% | 98.5% ± 1.6 |
| 10-fold CV test accuracy | 98.7% | 96.5% ± 2.3 (AUC 0.993) |

## 3. First comparison: ANN vs ensembles (same 3×10-fold CV for every model)
| Model | Accuracy | Sensitivity | ROC-AUC | Fit time |
|---|---|---|---|---|
| Logistic Regression | **97.8%** | 96.1% | 0.995 | <0.01 s |
| SVM (RBF) | 97.5% | 96.1% | 0.996 | 0.01 s |
| AdaBoost | 97.5% | 95.0% | 0.995 | 0.40 s |
| Stacking (ANN+RF+GB → LR) | 96.6% | 93.7% | 0.993 | 4.0 s |
| HistGradientBoosting | 96.4% | 93.4% | 0.993 | 0.12 s |
| Random Forest | 96.1% | 93.9% | 0.990 | 0.41 s |
| Gradient Boosting | 96.0% | 93.1% | 0.992 | 0.27 s |
| Bagging | 95.8% | 92.9% | 0.988 | 0.36 s |
| ANN-15 (paper setup) | 95.8% | 91.2% | 0.991 | 0.03 s |
| ANN-15 Adam (defaults) | 92.3% | 89.9% | 0.972 | 0.04 s |

Paired Wilcoxon tests against the ANN, on the same folds:
- Logistic Regression (p<0.001), SVM (p=0.006) and AdaBoost (p=0.003) are significantly better.
- RF, GB and Bagging are not significantly different from the ANN.

## 4. Initial observations (to discuss in class)
1. **We could not reproduce 98.8%.** Our ANN averages about 97% and varies by ±1.6 points from one random split to another (see `figures/01_ann/reproduction_30runs.png`). With only 86 test samples, a single misclassification changes accuracy by 1.2 points. The paper's figure is therefore within the range of one favourable split, but it is above the typical result.
2. **Sensitivity is the weak point.** It is about 95% for us versus 99.1% in the paper. Most of our errors are malignant cases classified as benign, which is the costlier mistake in a clinical setting.
3. **The ANN is not the best model on WDBC.** Simple linear models (Logistic Regression, linear-like SVM) beat it, which suggests the problem is close to linearly separable. This directly answers one of our research questions.
4. **Taguchi tuned an unimportant parameter.** The neuron count barely matters. Factors that would matter more, such as learning rate, regularisation and threshold, were never studied in the paper.
5. **Early stopping on a tiny validation set is unstable.** Training stopped anywhere from epoch 7 to epoch 996. Adam with default settings plus sklearn's internal early stopping underfits badly (92%).
6. **Problems in the paper itself:**
   - It says 31 inputs, but WDBC has 30 features.
   - Its 399/170 split does not match the 70/15/15 partition.
   - The best epoch is reported inconsistently (20 vs 26).
   - It gives no AUC value and no precision.
   - It does not explain how the 10-fold CV relates to the 70/15/15 split.

## 5. Updated plan for Week 12
- **Hyperparameter search.** Compare Taguchi with Grid Search, Random Search and Optuna (needs `pip install optuna`), and add learning rate, L2 weight decay, dropout and depth as factors.
- **Robustness.** Test with Gaussian noise added to the features, randomly missing values, and smaller training sets.
- **Explainability.** Use SHAP (`pip install shap`) on the ANN, Logistic Regression and XGBoost, plus permutation importance, and compare their explanations given the correlated features.
- **Research contribution.** Try a candidate hybrid: stacking a regularised ANN with LR/SVM, plus tuning the decision threshold to raise sensitivity.
- **Optional.** An RL-based search over architectures.

## 6. Skeleton run of the shared notebooks (shared protocol, seed 42)
First end-to-end run of notebooks 01–07 (3×10-fold CV on the 483-sample dev set + one evaluation on the 86-sample test set).
Each member will update their own line after improving their notebook.

| Model | CV accuracy | CV sensitivity | CV specificity | CV ROC-AUC | Test accuracy | Test FN | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression (reference) | 97.3% ± 2.0% | 95.2% | 98.6% | 0.993 | 98.8% | 1 | 0.06 |
| k-NN (tuned) | 97.2% ± 2.2% | 93.9% | 99.2% | 0.981 | 94.2% | 4 | 0.04 |
| SVM (tuned) | 97.0% ± 2.3% | 95.0% | 98.1% | 0.994 | 100.0% | 0 | 0.02 |
| Stacking (tuned) | 96.8% ± 3.1% | 94.1% | 98.5% | 0.993 | 100.0% | 0 | 11.92 |
| AdaBoost (tuned) | 96.8% ± 2.5% | 93.5% | 98.7% | 0.995 | 100.0% | 0 | 1.30 |
| Soft voting (ANN+RF+SVM+GB) | 96.8% ± 2.6% | 93.5% | 98.7% | 0.993 | 98.8% | 1 | 1.27 |
| ANN (tuned) | 96.3% ± 2.5% | 93.3% | 98.0% | 0.991 | 100.0% | 0 | 0.10 |
| Gradient Boosting (sklearn, default) | 95.8% ± 2.7% | 92.2% | 97.9% | 0.990 | 98.8% | 1 | 0.44 |
| XGBoost (tuned) | 95.7% ± 2.6% | 92.8% | 97.4% | 0.991 | 100.0% | 0 | 0.18 |
| Random Forest (tuned) | 95.5% ± 3.4% | 94.3% | 96.3% | 0.989 | 98.8% | 1 | 0.24 |
| Bagging (tuned) | 95.4% ± 2.9% | 92.2% | 97.4% | 0.985 | 98.8% | 1 | 0.19 |
| ANN-15 (paper setup) | 95.0% ± 2.8% | 89.8% | 98.1% | 0.987 | 100.0% | 0 | 0.11 |
| Decision Tree (tuned) | 92.0% ± 3.7% | 90.6% | 92.9% | 0.938 | 96.5% | 1 | 0.05 |

*Initial Week 11 run of the skeleton (default searches, generated by notebook `07`). Each member reruns and improves their notebook.*
*Note: the 86-sample test set is easy (several models reach 100%, i.e. 0 errors), so rank models on the 30-fold CV, not on the test set.*
