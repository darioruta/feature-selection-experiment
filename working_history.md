# Working history

## Project overview

A reproducible Python project for binary classification with a Gini decision tree. The synthetic dataset has 5,000 samples, 60 numeric features, and 5% positives. It mixes 8 informative, 8 redundant, and 44 noise features.

## Goal

Learn how to fit and evaluate a classifier on imbalanced data, compare feature rankings from different methods, and see how selecting fewer features affects held-out average precision (AP).

## Plan

1. Create the `feature-selection` Conda environment, pin dependencies, and generate the dataset in `data/`.
2. Make stratified train, validation, and test splits. Tune a Gini tree by validation AP and record AP and ROC AUC on all three splits.
3. Rank features by fitting one tree per feature, first with fixed settings and then with independent tuning. Evaluate cumulative top-k subsets. Explain the full tree with positive-class Tree SHAP and compare its ranking with both univariate rankings.
4. Extract embedded Gini importance from the optimal Phase 2 tree. Compare it with SHAP and both univariate rankings.

## Main findings

- The full tree was selected from 24 configurations. It used balanced class weights, at least 25 samples per leaf, and no depth cap. Test ROC AUC was 0.8638. The AP baseline was 0.0500. [Phase 2 metrics](results/decision_tree_metrics.json)
- Independent tuning changed 58 of 60 single-feature ranks. Using the new ranking with fixed settings raised validation AP and lowered test AP versus the original subset. Tuning each subset gave the highest test AP among the validation-selected models shown below. [Tuned results](results/feature_ranking_1_tuned.json)

| Model selected by validation AP | Features | Validation AP | Test AP |
|---|---:|---:|---:|
| Full Phase 2 tree | 60 | 0.5560 | 0.4674 |
| Original univariate ranking, fixed settings | 21 | 0.5926 | 0.4439 |
| Tuned univariate ranking, fixed subset settings | 25 | 0.6143 | 0.4112 |
| Tuned univariate ranking, tuned per subset | 10 | 0.6592 | 0.5949 |

- SHAP shared 3 of its top 10 features with each univariate ranking. SHAP and Gini ranked the same five features first in the same order, led by `feature_47`. They shared 8 of their top 10, with a Spearman correlation of 0.997. The top five accounted for 78.5% of weighted Gini impurity reduction. [SHAP comparison](results/feature_ranking_shap.json) · [Gini comparison](results/feature_ranking_gini.json)

## 2026-11-30 · Phase 1

1. Checked the workspace and confirmed Conda was available. Python.org listed Python 3.15.2 as the latest stable release.
2. Created the `feature-selection` Conda environment with Python 3.15.2 and pip from conda-forge.
3. Installed scikit-learn and SHAP. Pinned all installed Python packages in `requirements.txt`.
4. Generated `data/synthetic_classification.csv` with seed 42. It has 5,000 rows, 60 features (8 informative, 8 redundant, 44 noise), and a binary `target`.
5. Verified 4,750 negatives and 250 positives, finite feature values, and byte-for-byte regeneration. Checked that scikit-learn and SHAP import and that the installed packages match `requirements.txt`.

Regenerate from the project root with `conda run -n feature-selection python -B -m data.generate_dataset`.

## 2026-11-30 · Phase 2

1. Chose a stratified 60/20/20 split with seed 42. The numeric dataset needs no imputation, encoding, or scaling.
2. Implemented a grid search over depth, minimum leaf size, and class weighting for Gini trees. Select by validation average precision, then score every trial on test.
3. Installed Matplotlib for the evaluation plots and updated `requirements.txt`.
4. Ran all 24 trials. The selected tree uses balanced class weights, 25 samples per leaf minimum, and no depth cap. Validation AP was 0.5560 and test AP was 0.4674.
5. Saved all scores to `results/decision_tree_metrics.json` and three plots to `results/plots/`. Verified split sizes, class balance, trial scores, and dependency pins.
6. Moved the dataset generator to `data/` and updated the model import and regeneration command. Verified that the regenerated CSV and decision tree metrics match the existing files.

Rerun from the project root with `conda run -n feature-selection python -B -m src.decision_tree`.

## 2026-11-30 · Phase 3.1

1. Reused the Phase 2 split and winning Gini tree settings for single-feature ranking and top-k evaluation.
2. Implemented validation AP ranking for all 60 features and a cumulative sweep from 1 to 60 features. Recorded train, validation, and test AP for each fit.
3. Saved results to `results/feature_ranking_1.json` and two `univariate_*.png` plots. The best validation subset had 21 features (validation AP 0.5926, test AP 0.4439).
4. Verified all 120 fits, the plots, and the exact match between the 60-feature scores and Phase 2.

Rerun from the project root with `conda run -n feature-selection python -B -m src.feature_ranking_1`.

### Phase 3.1 tuning follow-up

1. Added a 40-configuration Gini grid for each feature and each top-k subset. Each search chooses its own settings by validation AP.
2. Added a fixed-settings sweep using the new ranking to measure the effect of changing feature order and membership.
3. Ran 4,800 candidate fits with four worker processes. Recorded candidate validation AP and selected-model scores in `results/feature_ranking_1_tuned.json`. Saved three comparison plots.
4. Found 58 rank changes. The new ranking with fixed settings selected 25 features (validation AP 0.6143, test AP 0.4112). Per-subset tuning selected 10 features (validation AP 0.6592, test AP 0.5949).
5. Verified all 180 reported models and that the original results reproduce byte for byte.

Run the tuning follow-up with `conda run -n feature-selection python -B -m src.feature_ranking_1 --tuned`.

## 2026-11-30 · Phase 3.2

1. Reused the full Phase 2 tree and validation split. Checked that class-1 SHAP contributions reconstruct the tree's class-1 probability.
2. Ranked 60 features by mean absolute SHAP. Saved the top-15 bar and beeswarm plots, one validation example waterfall, and a rank comparison plot.
3. Compared both Phase 3.1 rankings by Spearman correlation and top-k overlap. Each shared 3 of its top 10 features with SHAP. The correlations were 0.303 (fixed) and 0.275 (tuned).
4. Verified the scores, average ranks for ties, and waterfall prediction. Saved the full comparison to `results/feature_ranking_shap.json`.

Run from the project root with `conda run -n feature-selection python -B -m src.feature_ranking_shap`.

## 2026-11-30 · Phase 4

1. Committed Phase 3.2 as `2dcd569`, then refit the optimal Phase 2 tree on the original training split to extract its embedded Gini importance.
2. Saved all 60 importances and average ranks to `results/feature_ranking_gini.json`. Preserved raw scores and treated values within `1e-12` of zero as zero for ranking and plotting.
3. Found 19 features with measurable importance. The top five explain 78.5% of weighted impurity reduction. Gini and SHAP share 8 top-10 features.
4. Verified the Phase 2 metrics, reconstructed the weighted impurity reductions, and checked the comparison heatmap and ranking plot.

Run from the project root with `conda run -n feature-selection python -B -m src.feature_ranking_gini`.
