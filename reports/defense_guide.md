# Defense guide

For the whole team. The brief says every member must be able to explain every part, including the parts made by others.
Slides: `presentations/Final_presentation.pptx` (speaker notes under each slide). Demo: `notebooks/13_Live_Demo.ipynb`.

## Who presents what (about 20 minutes)

| Slides | Topic | Speaker | Time |
|---|---|---|---|
| 1–2 | Question and main answer | Sadek | 1.5 min |
| 3–5 | Paper, research questions, data | Merhbene | 3 min |
| 6 | Protocol | Melek | 1 min |
| 7 | Reproduction | Sadek | 1.5 min |
| 8 | Six tuning methods | Melek | 1 min |
| 9 | Search speed | Habouba | 1 min |
| 10–11 | Ensembles and the simple baseline | Ahd | 2.5 min |
| 12–13 | Robustness and XAI | Imen | 2.5 min |
| 14–15 | Missed cancers and RL | Habouba | 2.5 min |
| 16 | Live demo | Sadek | 2–3 min |
| 17 | Limits and next steps | Merhbene | 1 min |
| 18 | Conclusion | Sadek | 0.5 min |

This split is a proposal: change it if the team prefers another one, and update the speaker notes.

## Rehearsal plan
1. **Alone:** read the "Interpretation" cells of your own two notebooks, then those of `01`, `08`, `08.1` and `10`.
2. **In pairs:** explain each other's notebooks. Suggested pairs: Sadek and Imen, Merhbene and Ahd, Melek and Habouba.
3. **Full run:** once with a timer, once with the questions below asked to a random member.
4. **Before the defense:** run `13_Live_Demo.ipynb` from top to bottom and keep it open. If it fails, slide 16 has the numbers.

## Questions every member must answer

**Why did you not get 98.8%?**
Over 30 random splits we get 96.7% ± 1.4. Only 2 runs reach 98.8%, so the published number looks like a favourable split. The paper also leaves out the training settings, and 22 of its 30 test accuracies cannot be obtained with 170 patients.

**What does Taguchi do, and was it useful?**
It tests a few well-chosen combinations and keeps the one with the best signal-to-noise ratio. Here it tuned the number of neurons, which changes that ratio by only 0.04 dB. The data split matters more (0.14 dB).

**Which tuning method is the best?**
None, for the final model: Friedman p = 0.13. Random Search came within 1% of its own best score first (4 trainings). We do not claim that GP or TPE are faster, because their 9 trainings fall in the random start-up.

**Why Friedman, then Wilcoxon, then Holm?**
Friedman asks whether the models differ at all. Wilcoxon compares two models on the same 30 folds without assuming normal data. Holm corrects the p-values because we run many tests.

**Does "not significant" mean the models are equal?**
No. It means our data does not show a difference. A small real difference could exist.

**Why use stacking if logistic regression does as well?**
On clean data we would not. 97.5% against 97.3%, Holm p = 1.0, and 8 s against 0.1 s to train. Stacking is the best of the 12 models under damaged data, but we did not test the logistic regression there.

**Is there any data leakage?**
Scaling and imputation are inside the pipeline, so they learn from the training fold only. Tuning uses the development set. The test set is used once per model.

**Why does boosting suffer from wrong labels?**
Each new tree corrects the remaining errors, so it also learns the wrong labels. With 20% wrong labels, boosting loses 8 to 11 points and the ANNs 2 to 3.

**Why do missing values cause missed cancers?**
We replace them with the training median, and most patients are benign. The filled-in values make a cancer look benign.

**SHAP, LIME, permutation: what is the difference?**
SHAP shares one prediction between the features. LIME fits a simple model around one patient. Permutation measures how much the score drops when a feature is shuffled. All three are unreliable when features are strongly correlated, so we also group them.

**Do the explanations prove what causes cancer?**
No. They describe what the model uses, not biology.

**What are the state, action and reward of the RL agent?**
One constant state, because the task never changes and the four decisions are independent (a bandit-like problem). The action is the ANN configuration. The reward is its F1 on the 5 tuning folds.

**Why does the test set show 100% for several models?**
It has 86 patients and happens to be easy. One error is 1.2 points. We base conclusions on the 30 folds.

**What would you do next?**
Test the logistic regression under damaged data, use a harder dataset, and measure tuning optimism with nested cross-validation.
