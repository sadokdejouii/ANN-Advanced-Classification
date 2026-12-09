# Step 09: Robustness + XAI + statistics, one prompt per member

The lead (member 1, Mohamed Sadek Déjoui) has finished `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb`
and the shared code in `src/robustness.py` and `src/xai.py`. **Wait until his PR is merged into `main`, then `git pull origin main`**
before starting. Each member copies **their** prompt below into their AI assistant (Claude Code, ChatGPT…), from the
`=====` line to the next one.

After all 6 notebooks are merged, the comparison notebook (`09_Compare_Robustness_XAI`) reads
`results/robustness/*_folds.csv` and `results/xai/*_importance.csv` from all 12 models.

====================================================================================================
PROMPT FOR MEMBER 2: Mohamed Merhbene  (branch `mohamed`)
====================================================================================================

You are helping me (Mohamed Merhbene, member 2 of a 6-person ESPRIT ML team) on the repository
github.com/sadokdejouii/ANN-Advanced-Classification (project: ANN & Ensemble Learning on the WDBC
breast-cancer dataset, reference paper Rahman et al. 2021). Read CLAUDE.md and README.md first.

## My two models (already done, do NOT re-tune them)
- Part 1: notebook `notebooks/03.1_ANN_RandomSearch.ipynb` -> ANN tuned by my search method, results in
  `results/<slug of "ANN Random Search">_summary.csv` / `_folds.csv`.
- Part 2: notebook `notebooks/03.2_LightGBM.ipynb` -> my ensemble, results in
  `results/<slug of "LightGBM (Optuna TPE)">_summary.csv` / `_folds.csv`.

## The task: step 09 = Robustness + XAI + statistics of MY two models
Create ONE new notebook: `notebooks/09.02_Robustness_XAI_RandomSearch_LightGBM.ipynb`.
Use the lead's notebook `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb` as the TEMPLATE: same
sections, same order, same figures, same tables, same kind of interpretation. Only the two models change.
All the shared code is already in `src/robustness.py` and `src/xai.py` (read both). Do NOT edit `src/`.

1. Setup cell: copy the "Setup: identical in every notebook" cell, then the imports of the template plus:
   `from lightgbm import LGBMClassifier`
   FIG = figure_dir("09.02_robustness_xai")
2. The two tuned models, read from my result files (never type the numbers by hand):
   ann_params = load_params("ANN Random Search")
   ens_params = load_params("LightGBM (Optuna TPE)")
   make_my_ann = lambda: make_ann(**ann_params)
   make_my_ens = lambda: LGBMClassifier(**ens_params, random_state=SEED, n_jobs=1, verbose=-1)
   MODELS = {"ANN Random Search": make_my_ann, "LightGBM (Optuna TPE)": make_my_ens}
   Check cell: the "clean" condition must reproduce exactly the 30 fold accuracies of my `_folds.csv`
   (print True/False like the template). If it prints False, stop and find out why (wrong params, a
   missing argument such as random_state, etc.).
3. Robustness: `run_robustness(make, name, rerun=RERUN)` for both models (4 damage types x 3 levels on
   the 30 shared folds = 390 trainings per model; the damage is identical for every member, so the team
   can compare everything later). Table of accuracy, drop vs clean and sensitivity; the 2x4 curve figure;
   `drop_tests` (each level vs clean, Wilcoxon + Holm) and `pairwise_tests` (my ANN vs my ensemble per
   condition, Wilcoxon + Holm).
4. XAI on the 86 test patients: `shap_explain` (SHAP permutation explainer, same settings for everyone),
   `permutation_scores`, `group_importance` (mean + error + worst summed), the 3-panel importance figure,
   the 2 beeswarm plots, and the agreement table (`compare_rankings`: Spearman rho and shared top-10
   between my two models, and SHAP vs permutation inside each model). `save_importance` for both.
5. Errors: `oof_predictions` for both models (483 dev patients, 10 folds); count missed cancers and false
   alarms, missed by both / only by one model; profile of the cancers missed by both vs the benign and
   malignant medians; LIME (`lime_explain`) on every TEST cancer missed by at least one of my models,
   explained with BOTH models (if none is missed, explain the 2 test cancers with the lowest P(malignant)).
6. Statistics summary table (all significant tests), then a Conclusion table: each hypothesis ->
   confirmed / partly / not confirmed, with the numbers.

## Hypotheses to state at the top (adapt them, keep them testable)
- H1: feature noise and missing values up to 10-30% cost both models less than 2 points.
- H2: LightGBM (boosting, 62 leaves) is hurt more by label noise than the ANN. H3: LightGBM collapses with 25% of the data because of min_child_samples.
- H3: with 25% of the training data the more complex model loses more.
- H4: both models rely on the same groups of measurements (size, concave points) even if the single
  features differ (radius / perimeter / area are ~0.99 correlated and share the credit).
- H5: most missed cancers are missed by both models (they look benign).

## Important for my models
Watch the 25% training-size condition: your tuned `min_child_samples = 46` is larger than some classes in a 25% fold (about 45 cancers), so LightGBM may fail to split and collapse to predicting 'benign'. If it happens, it is a real finding: show it, explain it, and test it statistically. Do NOT re-tune to hide it.

## Rules
- Write ONLY these files: `notebooks/09.02_Robustness_XAI_RandomSearch_LightGBM.ipynb`, `figures/09.02_robustness_xai/*`,
  `results/robustness/<my two slugs>_folds.csv`, `results/xai/<my two slugs>_*.csv`. Nothing else
  (not src/, not README, not other members' files) -> no merge conflicts.
- No leakage: the test set is only used for the final explanation, never for training or tuning.
- Fixed seed 42 everywhere (already handled by src/). Every figure: title, axis labels, saved at 150 dpi.
- Interpretation cells must use MY numbers (write them after running), in English, short and clear:
  what happened, why (link to how the model works), is it significant (p Holm), what it means for a doctor
  (missed cancers = sensitivity matters most).
- Run the whole notebook top to bottom (Restart & Run all, or
  `jupyter nbconvert --to notebook --execute --inplace notebooks/09.02_...ipynb`) with 0 errors.

## Git (I run it myself, give me the commands)
    git checkout mohamed
    git pull origin main
    git add notebooks/09.02_Robustness_XAI_RandomSearch_LightGBM.ipynb figures/09.02_robustness_xai results/robustness results/xai
    git commit -m "09.02: robustness + XAI + statistics of ANN Random Search and LightGBM (Optuna TPE)"
    git push origin mohamed
Then open a Pull Request mohamed -> main on GitHub.
Never commit tokens (in Colab use Colab Secrets GITHUB_TOKEN).

====================================================================================================
PROMPT FOR MEMBER 3: Melek Ben Rejeb  (branch `melek`)
====================================================================================================

You are helping me (Melek Ben Rejeb, member 3 of a 6-person ESPRIT ML team) on the repository
github.com/sadokdejouii/ANN-Advanced-Classification (project: ANN & Ensemble Learning on the WDBC
breast-cancer dataset, reference paper Rahman et al. 2021). Read CLAUDE.md and README.md first.

## My two models (already done, do NOT re-tune them)
- Part 1: notebook `notebooks/04.1_ANN_BayesianGP.ipynb` -> ANN tuned by my search method, results in
  `results/<slug of "ANN Bayesian GP">_summary.csv` / `_folds.csv`.
- Part 2: notebook `notebooks/04.2_CatBoost.ipynb` -> my ensemble, results in
  `results/<slug of "CatBoost (Optuna TPE)">_summary.csv` / `_folds.csv`.

## The task: step 09 = Robustness + XAI + statistics of MY two models
Create ONE new notebook: `notebooks/09.03_Robustness_XAI_BayesianGP_CatBoost.ipynb`.
Use the lead's notebook `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb` as the TEMPLATE: same
sections, same order, same figures, same tables, same kind of interpretation. Only the two models change.
All the shared code is already in `src/robustness.py` and `src/xai.py` (read both). Do NOT edit `src/`.

1. Setup cell: copy the "Setup: identical in every notebook" cell, then the imports of the template plus:
   `from catboost import CatBoostClassifier`
   FIG = figure_dir("09.03_robustness_xai")
2. The two tuned models, read from my result files (never type the numbers by hand):
   ann_params = load_params("ANN Bayesian GP")
   ens_params = load_params("CatBoost (Optuna TPE)")
   make_my_ann = lambda: make_ann(**ann_params)
   make_my_ens = lambda: CatBoostClassifier(**ens_params, random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False)
   MODELS = {"ANN Bayesian GP": make_my_ann, "CatBoost (Optuna TPE)": make_my_ens}
   Check cell: the "clean" condition must reproduce exactly the 30 fold accuracies of my `_folds.csv`
   (print True/False like the template). If it prints False, stop and find out why (wrong params, a
   missing argument such as random_state, etc.).
3. Robustness: `run_robustness(make, name, rerun=RERUN)` for both models (4 damage types x 3 levels on
   the 30 shared folds = 390 trainings per model; the damage is identical for every member, so the team
   can compare everything later). Table of accuracy, drop vs clean and sensitivity; the 2x4 curve figure;
   `drop_tests` (each level vs clean, Wilcoxon + Holm) and `pairwise_tests` (my ANN vs my ensemble per
   condition, Wilcoxon + Holm).
4. XAI on the 86 test patients: `shap_explain` (SHAP permutation explainer, same settings for everyone),
   `permutation_scores`, `group_importance` (mean + error + worst summed), the 3-panel importance figure,
   the 2 beeswarm plots, and the agreement table (`compare_rankings`: Spearman rho and shared top-10
   between my two models, and SHAP vs permutation inside each model). `save_importance` for both.
5. Errors: `oof_predictions` for both models (483 dev patients, 10 folds); count missed cancers and false
   alarms, missed by both / only by one model; profile of the cancers missed by both vs the benign and
   malignant medians; LIME (`lime_explain`) on every TEST cancer missed by at least one of my models,
   explained with BOTH models (if none is missed, explain the 2 test cancers with the lowest P(malignant)).
6. Statistics summary table (all significant tests), then a Conclusion table: each hypothesis ->
   confirmed / partly / not confirmed, with the numbers.

## Hypotheses to state at the top (adapt them, keep them testable)
- H1: feature noise and missing values up to 10-30% cost both models less than 2 points.
- H2: CatBoost's ordered boosting and shallow trees (depth 2) make it more robust to label noise than other boosters. Compare with the ANN.
- H3: with 25% of the training data the more complex model loses more.
- H4: both models rely on the same groups of measurements (size, concave points) even if the single
  features differ (radius / perimeter / area are ~0.99 correlated and share the credit).
- H5: most missed cancers are missed by both models (they look benign).

## Important for my models
CatBoost is slower than the other boosters: run the robustness cell once with RERUN = True, then set it back to False (the CSV is cached).

## Rules
- Write ONLY these files: `notebooks/09.03_Robustness_XAI_BayesianGP_CatBoost.ipynb`, `figures/09.03_robustness_xai/*`,
  `results/robustness/<my two slugs>_folds.csv`, `results/xai/<my two slugs>_*.csv`. Nothing else
  (not src/, not README, not other members' files) -> no merge conflicts.
- No leakage: the test set is only used for the final explanation, never for training or tuning.
- Fixed seed 42 everywhere (already handled by src/). Every figure: title, axis labels, saved at 150 dpi.
- Interpretation cells must use MY numbers (write them after running), in English, short and clear:
  what happened, why (link to how the model works), is it significant (p Holm), what it means for a doctor
  (missed cancers = sensitivity matters most).
- Run the whole notebook top to bottom (Restart & Run all, or
  `jupyter nbconvert --to notebook --execute --inplace notebooks/09.03_...ipynb`) with 0 errors.

## Git (I run it myself, give me the commands)
    git checkout melek
    git pull origin main
    git add notebooks/09.03_Robustness_XAI_BayesianGP_CatBoost.ipynb figures/09.03_robustness_xai results/robustness results/xai
    git commit -m "09.03: robustness + XAI + statistics of ANN Bayesian GP and CatBoost (Optuna TPE)"
    git push origin melek
Then open a Pull Request melek -> main on GitHub.
Never commit tokens (in Colab use Colab Secrets GITHUB_TOKEN).

====================================================================================================
PROMPT FOR MEMBER 4: Ahmed Amine Habouba  (branch `habouba`)
====================================================================================================

You are helping me (Ahmed Amine Habouba, member 4 of a 6-person ESPRIT ML team) on the repository
github.com/sadokdejouii/ANN-Advanced-Classification (project: ANN & Ensemble Learning on the WDBC
breast-cancer dataset, reference paper Rahman et al. 2021). Read CLAUDE.md and README.md first.

## My two models (already done, do NOT re-tune them)
- Part 1: notebook `notebooks/05.1_ANN_OptunaTPE.ipynb` -> ANN tuned by my search method, results in
  `results/<slug of "ANN Optuna TPE">_summary.csv` / `_folds.csv`.
- Part 2: notebook `notebooks/05.2_HistGradientBoosting.ipynb` -> my ensemble, results in
  `results/<slug of "HistGradientBoosting (Optuna TPE)">_summary.csv` / `_folds.csv`.

## The task: step 09 = Robustness + XAI + statistics of MY two models
Create ONE new notebook: `notebooks/09.04_Robustness_XAI_OptunaTPE_HistGB.ipynb`.
Use the lead's notebook `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb` as the TEMPLATE: same
sections, same order, same figures, same tables, same kind of interpretation. Only the two models change.
All the shared code is already in `src/robustness.py` and `src/xai.py` (read both). Do NOT edit `src/`.

1. Setup cell: copy the "Setup: identical in every notebook" cell, then the imports of the template plus:
   `from sklearn.ensemble import HistGradientBoostingClassifier`
   FIG = figure_dir("09.04_robustness_xai")
2. The two tuned models, read from my result files (never type the numbers by hand):
   ann_params = load_params("ANN Optuna TPE")
   ens_params = load_params("HistGradientBoosting (Optuna TPE)")
   make_my_ann = lambda: make_ann(**ann_params)
   make_my_ens = lambda: HistGradientBoostingClassifier(**ens_params, random_state=SEED, early_stopping=False)
   MODELS = {"ANN Optuna TPE": make_my_ann, "HistGradientBoosting (Optuna TPE)": make_my_ens}
   Check cell: the "clean" condition must reproduce exactly the 30 fold accuracies of my `_folds.csv`
   (print True/False like the template). If it prints False, stop and find out why (wrong params, a
   missing argument such as random_state, etc.).
3. Robustness: `run_robustness(make, name, rerun=RERUN)` for both models (4 damage types x 3 levels on
   the 30 shared folds = 390 trainings per model; the damage is identical for every member, so the team
   can compare everything later). Table of accuracy, drop vs clean and sensitivity; the 2x4 curve figure;
   `drop_tests` (each level vs clean, Wilcoxon + Holm) and `pairwise_tests` (my ANN vs my ensemble per
   condition, Wilcoxon + Holm).
4. XAI on the 86 test patients: `shap_explain` (SHAP permutation explainer, same settings for everyone),
   `permutation_scores`, `group_importance` (mean + error + worst summed), the 3-panel importance figure,
   the 2 beeswarm plots, and the agreement table (`compare_rankings`: Spearman rho and shared top-10
   between my two models, and SHAP vs permutation inside each model). `save_importance` for both.
5. Errors: `oof_predictions` for both models (483 dev patients, 10 folds); count missed cancers and false
   alarms, missed by both / only by one model; profile of the cancers missed by both vs the benign and
   malignant medians; LIME (`lime_explain`) on every TEST cancer missed by at least one of my models,
   explained with BOTH models (if none is missed, explain the 2 test cancers with the lowest P(malignant)).
6. Statistics summary table (all significant tests), then a Conclusion table: each hypothesis ->
   confirmed / partly / not confirmed, with the numbers.

## Hypotheses to state at the top (adapt them, keep them testable)
- H1: feature noise and missing values up to 10-30% cost both models less than 2 points.
- H2: boosting is hurt more by label noise than the ANN. Extra: native NaN handling beats median imputation.
- H3: with 25% of the training data the more complex model loses more.
- H4: both models rely on the same groups of measurements (size, concave points) even if the single
  features differ (radius / perimeter / area are ~0.99 correlated and share the credit).
- H5: most missed cancers are missed by both models (they look benign).

## Important for my models
HistGradientBoosting handles missing values natively. Our protocol still fills them with the training median (the same for everyone), so as an extra experiment you may also run the 'missing' condition WITHOUT the imputer and compare. Mark it clearly as an extra.

## Rules
- Write ONLY these files: `notebooks/09.04_Robustness_XAI_OptunaTPE_HistGB.ipynb`, `figures/09.04_robustness_xai/*`,
  `results/robustness/<my two slugs>_folds.csv`, `results/xai/<my two slugs>_*.csv`. Nothing else
  (not src/, not README, not other members' files) -> no merge conflicts.
- No leakage: the test set is only used for the final explanation, never for training or tuning.
- Fixed seed 42 everywhere (already handled by src/). Every figure: title, axis labels, saved at 150 dpi.
- Interpretation cells must use MY numbers (write them after running), in English, short and clear:
  what happened, why (link to how the model works), is it significant (p Holm), what it means for a doctor
  (missed cancers = sensitivity matters most).
- Run the whole notebook top to bottom (Restart & Run all, or
  `jupyter nbconvert --to notebook --execute --inplace notebooks/09.04_...ipynb`) with 0 errors.

## Git (I run it myself, give me the commands)
    git checkout habouba
    git pull origin main
    git add notebooks/09.04_Robustness_XAI_OptunaTPE_HistGB.ipynb figures/09.04_robustness_xai results/robustness results/xai
    git commit -m "09.04: robustness + XAI + statistics of ANN Optuna TPE and HistGradientBoosting (Optuna TPE)"
    git push origin habouba
Then open a Pull Request habouba -> main on GitHub.
Never commit tokens (in Colab use Colab Secrets GITHUB_TOKEN).

====================================================================================================
PROMPT FOR MEMBER 5: Imen Goutali  (branch `imen`)
====================================================================================================

You are helping me (Imen Goutali, member 5 of a 6-person ESPRIT ML team) on the repository
github.com/sadokdejouii/ANN-Advanced-Classification (project: ANN & Ensemble Learning on the WDBC
breast-cancer dataset, reference paper Rahman et al. 2021). Read CLAUDE.md and README.md first.

## My two models (already done, do NOT re-tune them)
- Part 1: notebook `notebooks/06.1_ANN_Hyperband.ipynb` -> ANN tuned by my search method, results in
  `results/<slug of "ann_hyperband">_summary.csv` / `_folds.csv`.
- Part 2: notebook `notebooks/06.2_ExtraTrees.ipynb` -> my ensemble, results in
  `results/<slug of "extra_trees_optuna_tpe">_summary.csv` / `_folds.csv`.

## The task: step 09 = Robustness + XAI + statistics of MY two models
Create ONE new notebook: `notebooks/09.05_Robustness_XAI_Hyperband_ExtraTrees.ipynb`.
Use the lead's notebook `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb` as the TEMPLATE: same
sections, same order, same figures, same tables, same kind of interpretation. Only the two models change.
All the shared code is already in `src/robustness.py` and `src/xai.py` (read both). Do NOT edit `src/`.

1. Setup cell: copy the "Setup: identical in every notebook" cell, then the imports of the template plus:
   `from sklearn.ensemble import ExtraTreesClassifier`
   FIG = figure_dir("09.05_robustness_xai")
2. The two tuned models, read from my result files (never type the numbers by hand):
   ann_params = load_params("ann_hyperband")
   ens_params = load_params("extra_trees_optuna_tpe")
   make_my_ann = lambda: make_ann(**ann_params)
   make_my_ens = lambda: ExtraTreesClassifier(**ens_params, random_state=SEED, n_jobs=1)
   MODELS = {"ann_hyperband": make_my_ann, "extra_trees_optuna_tpe": make_my_ens}
   Check cell: the "clean" condition must reproduce exactly the 30 fold accuracies of my `_folds.csv`
   (print True/False like the template). If it prints False, stop and find out why (wrong params, a
   missing argument such as random_state, etc.).
3. Robustness: `run_robustness(make, name, rerun=RERUN)` for both models (4 damage types x 3 levels on
   the 30 shared folds = 390 trainings per model; the damage is identical for every member, so the team
   can compare everything later). Table of accuracy, drop vs clean and sensitivity; the 2x4 curve figure;
   `drop_tests` (each level vs clean, Wilcoxon + Holm) and `pairwise_tests` (my ANN vs my ensemble per
   condition, Wilcoxon + Holm).
4. XAI on the 86 test patients: `shap_explain` (SHAP permutation explainer, same settings for everyone),
   `permutation_scores`, `group_importance` (mean + error + worst summed), the 3-panel importance figure,
   the 2 beeswarm plots, and the agreement table (`compare_rankings`: Spearman rho and shared top-10
   between my two models, and SHAP vs permutation inside each model). `save_importance` for both.
5. Errors: `oof_predictions` for both models (483 dev patients, 10 folds); count missed cancers and false
   alarms, missed by both / only by one model; profile of the cancers missed by both vs the benign and
   malignant medians; LIME (`lime_explain`) on every TEST cancer missed by at least one of my models,
   explained with BOTH models (if none is missed, explain the 2 test cancers with the lowest P(malignant)).
6. Statistics summary table (all significant tests), then a Conclusion table: each hypothesis ->
   confirmed / partly / not confirmed, with the numbers.

## Hypotheses to state at the top (adapt them, keep them testable)
- H1: feature noise and missing values up to 10-30% cost both models less than 2 points.
- H2: Extra Trees (bagging of random trees, averaged votes) is MORE robust to label noise than boosting and maybe than the ANN, because averaging dilutes wrong labels.
- H3: with 25% of the training data the more complex model loses more.
- H4: both models rely on the same groups of measurements (size, concave points) even if the single
  features differ (radius / perimeter / area are ~0.99 correlated and share the credit).
- H5: most missed cancers are missed by both models (they look benign).

## Important for my models
Your result files are named `ann_hyperband_*` and `extra_trees_optuna_tpe_*`, so use exactly these names in `load_params`. Your saved ExtraTrees params contain `max_features_type` (an Optuna helper, not a sklearn argument). Convert it before building: `ens_params['max_features'] = ens_params.pop('max_features_type')` (it is 'log2'; if it were 'float', use the saved `max_features_float` instead).

## Rules
- Write ONLY these files: `notebooks/09.05_Robustness_XAI_Hyperband_ExtraTrees.ipynb`, `figures/09.05_robustness_xai/*`,
  `results/robustness/<my two slugs>_folds.csv`, `results/xai/<my two slugs>_*.csv`. Nothing else
  (not src/, not README, not other members' files) -> no merge conflicts.
- No leakage: the test set is only used for the final explanation, never for training or tuning.
- Fixed seed 42 everywhere (already handled by src/). Every figure: title, axis labels, saved at 150 dpi.
- Interpretation cells must use MY numbers (write them after running), in English, short and clear:
  what happened, why (link to how the model works), is it significant (p Holm), what it means for a doctor
  (missed cancers = sensitivity matters most).
- Run the whole notebook top to bottom (Restart & Run all, or
  `jupyter nbconvert --to notebook --execute --inplace notebooks/09.05_...ipynb`) with 0 errors.

## Git (I run it myself, give me the commands)
    git checkout imen
    git pull origin main
    git add notebooks/09.05_Robustness_XAI_Hyperband_ExtraTrees.ipynb figures/09.05_robustness_xai results/robustness results/xai
    git commit -m "09.05: robustness + XAI + statistics of ann_hyperband and extra_trees_optuna_tpe"
    git push origin imen
Then open a Pull Request imen -> main on GitHub.
Never commit tokens (in Colab use Colab Secrets GITHUB_TOKEN).

====================================================================================================
PROMPT FOR MEMBER 6: Ahd Ben Abdlh  (branch `ahd`)
====================================================================================================

You are helping me (Ahd Ben Abdlh, member 6 of a 6-person ESPRIT ML team) on the repository
github.com/sadokdejouii/ANN-Advanced-Classification (project: ANN & Ensemble Learning on the WDBC
breast-cancer dataset, reference paper Rahman et al. 2021). Read CLAUDE.md and README.md first.

## My two models (already done, do NOT re-tune them)
- Part 1: notebook `notebooks/07.1_ANN_Genetic.ipynb` -> ANN tuned by my search method, results in
  `results/<slug of "ANN Genetic NSGA-II">_summary.csv` / `_folds.csv`.
- Part 2: notebook `notebooks/07.2_Stacking.ipynb` -> my ensemble, results in
  `results/<slug of "Stacking (Optuna TPE)">_summary.csv` / `_folds.csv`.

## The task: step 09 = Robustness + XAI + statistics of MY two models
Create ONE new notebook: `notebooks/09.06_Robustness_XAI_Genetic_Stacking.ipynb`.
Use the lead's notebook `notebooks/09.02_Robustness_XAI_GridSearch_XGBoost.ipynb` as the TEMPLATE: same
sections, same order, same figures, same tables, same kind of interpretation. Only the two models change.
All the shared code is already in `src/robustness.py` and `src/xai.py` (read both). Do NOT edit `src/`.

1. Setup cell: copy the "Setup: identical in every notebook" cell, then the imports of the template plus:
   `# copy the DEFAULTS dict and the build(params) function from notebooks/07.2_Stacking.ipynb into this notebook`
   FIG = figure_dir("09.06_robustness_xai")
2. The two tuned models, read from my result files (never type the numbers by hand):
   ann_params = load_params("ANN Genetic NSGA-II")
   ens_params = load_params("Stacking (Optuna TPE)")
   make_my_ann = lambda: make_ann(**ann_params)
   make_my_ens = lambda: build(ens_params)   # your own build() from 07.2 (ANN + SVM + LR + ExtraTrees, logistic meta-learner)
   MODELS = {"ANN Genetic NSGA-II": make_my_ann, "Stacking (Optuna TPE)": make_my_ens}
   Check cell: the "clean" condition must reproduce exactly the 30 fold accuracies of my `_folds.csv`
   (print True/False like the template). If it prints False, stop and find out why (wrong params, a
   missing argument such as random_state, etc.).
3. Robustness: `run_robustness(make, name, rerun=RERUN)` for both models (4 damage types x 3 levels on
   the 30 shared folds = 390 trainings per model; the damage is identical for every member, so the team
   can compare everything later). Table of accuracy, drop vs clean and sensitivity; the 2x4 curve figure;
   `drop_tests` (each level vs clean, Wilcoxon + Holm) and `pairwise_tests` (my ANN vs my ensemble per
   condition, Wilcoxon + Holm).
4. XAI on the 86 test patients: `shap_explain` (SHAP permutation explainer, same settings for everyone),
   `permutation_scores`, `group_importance` (mean + error + worst summed), the 3-panel importance figure,
   the 2 beeswarm plots, and the agreement table (`compare_rankings`: Spearman rho and shared top-10
   between my two models, and SHAP vs permutation inside each model). `save_importance` for both.
5. Errors: `oof_predictions` for both models (483 dev patients, 10 folds); count missed cancers and false
   alarms, missed by both / only by one model; profile of the cancers missed by both vs the benign and
   malignant medians; LIME (`lime_explain`) on every TEST cancer missed by at least one of my models,
   explained with BOTH models (if none is missed, explain the 2 test cancers with the lowest P(malignant)).
6. Statistics summary table (all significant tests), then a Conclusion table: each hypothesis ->
   confirmed / partly / not confirmed, with the numbers.

## Hypotheses to state at the top (adapt them, keep them testable)
- H1: feature noise and missing values up to 10-30% cost both models less than 2 points.
- H2: Stacking is the most robust model because its base learners make different errors. H4: the meta-learner relies mostly on the SVM and LR.
- H3: with 25% of the training data the more complex model loses more.
- H4: both models rely on the same groups of measurements (size, concave points) even if the single
  features differ (radius / perimeter / area are ~0.99 correlated and share the credit).
- H5: most missed cancers are missed by both models (they look benign).

## Important for my models
Stacking is about 80x slower than the other models (about 8 s per fit, 390 fits): the robustness run can take 10-30 minutes. Run it once with RERUN = True (in Colab or locally), then keep RERUN = False. The SHAP explainer is also slower; if needed, explain 40 test patients instead of 86 and SAY so in the notebook. Extra XAI only you can do: show the weights of the logistic meta-learner (which base model the stack trusts most).

## Rules
- Write ONLY these files: `notebooks/09.06_Robustness_XAI_Genetic_Stacking.ipynb`, `figures/09.06_robustness_xai/*`,
  `results/robustness/<my two slugs>_folds.csv`, `results/xai/<my two slugs>_*.csv`. Nothing else
  (not src/, not README, not other members' files) -> no merge conflicts.
- No leakage: the test set is only used for the final explanation, never for training or tuning.
- Fixed seed 42 everywhere (already handled by src/). Every figure: title, axis labels, saved at 150 dpi.
- Interpretation cells must use MY numbers (write them after running), in English, short and clear:
  what happened, why (link to how the model works), is it significant (p Holm), what it means for a doctor
  (missed cancers = sensitivity matters most).
- Run the whole notebook top to bottom (Restart & Run all, or
  `jupyter nbconvert --to notebook --execute --inplace notebooks/09.06_...ipynb`) with 0 errors.

## Git (I run it myself, give me the commands)
    git checkout ahd
    git pull origin main
    git add notebooks/09.06_Robustness_XAI_Genetic_Stacking.ipynb figures/09.06_robustness_xai results/robustness results/xai
    git commit -m "09.06: robustness + XAI + statistics of ANN Genetic NSGA-II and Stacking (Optuna TPE)"
    git push origin ahd
Then open a Pull Request ahd -> main on GitHub.
Never commit tokens (in Colab use Colab Secrets GITHUB_TOKEN).

