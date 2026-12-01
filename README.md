# Feature selection with a decision tree

A small example of imbalanced binary classification. It uses average precision to see whether fewer features improve predictions, and compares rankings from single-feature models, Gini importance, and SHAP.

With Python 3.15.2 in an active Conda environment, run from the project root:

```sh
python -m pip install -r requirements.txt
python -B -m src.decision_tree
python -B -m src.feature_ranking_1
python -B -m src.feature_ranking_1 --tuned
python -B -m src.feature_ranking_shap
python -B -m src.feature_ranking_gini
```

The dataset is included in [data/](data/). Metrics and plots go to [results/](results/).
