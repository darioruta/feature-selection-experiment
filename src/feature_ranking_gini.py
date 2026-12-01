"""Rank features by the optimal Phase 2 tree's built-in Gini importance."""

import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.tree import DecisionTreeClassifier

from src.decision_tree import PLOTS_DIR, RESULTS_DIR, load_splits
from src.feature_ranking_1 import load_tree_params


ZERO_TOLERANCE = 1e-12
TOP_COUNTS = (5, 10, 15)
METHOD_LABELS = {
    "gini": "Gini",
    "shap": "SHAP",
    "univariate_fixed": "Univariate\nfixed",
    "univariate_tuned": "Univariate\ntuned",
}


def load_report(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        raise SystemExit(f"Missing {filename}. Run the associated Phase 3 module first.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_plots(gini, correlations):
    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    positive = gini[gini > 0]
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    bars = ax.barh(positive.index, positive.values, color="#147d64", height=0.72)
    ax.bar_label(bars, fmt=lambda value: f"{value:.2%}", padding=5, fontsize=8)
    ax.invert_yaxis()
    ax.set(
        title="Embedded feature importance · Phase 2 Gini tree",
        xlabel="Share of total weighted impurity decrease", xlim=(0, positive.max() * 1.19),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.90")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(PLOTS_DIR / "gini_feature_ranking.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    heatmap = ax.imshow(correlations, cmap="RdBu", vmin=-1, vmax=1)
    labels = [METHOD_LABELS[method] for method in correlations.columns]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Agreement across feature ranking methods")
    for row, first in enumerate(correlations.index):
        for column, second in enumerate(correlations.columns):
            value = correlations.loc[first, second]
            ax.text(column, row, f"{value:.3f}", ha="center", va="center",
                    color="white" if abs(value) > 0.65 else "#222222")
    fig.colorbar(heatmap, ax=ax, label="Spearman rank correlation", shrink=0.8)
    fig.savefig(PLOTS_DIR / "gini_rank_comparison.png", dpi=160)
    plt.close(fig)


def main():
    tree_params = load_tree_params()
    train_features, train_target = load_splits()["train"]
    model = DecisionTreeClassifier(**tree_params)
    model.fit(train_features, train_target)

    # This is scikit-learn's normalized, sample-weighted impurity decrease.
    raw_gini = pd.Series(model.feature_importances_, index=train_features.columns)
    gini = raw_gini.mask(raw_gini.abs() <= ZERO_TOLERANCE, 0.0)
    shap_ranking = load_report("feature_ranking_shap.json")["shap_ranking"]
    fixed_ranking = load_report("feature_ranking_1.json")["single_feature_ranking"]
    tuned_ranking = load_report("feature_ranking_1_tuned.json")["single_feature_ranking"]
    scores = pd.DataFrame({
        "gini": gini,
        "shap": {row["feature"]: row["mean_abs_shap"] for row in shap_ranking},
        "univariate_fixed": {row["feature"]: row["average_precision"]["validation"] for row in fixed_ranking},
        "univariate_tuned": {row["feature"]: row["average_precision"]["validation"] for row in tuned_ranking},
    }, index=train_features.columns)
    if scores.isna().any().any():
        raise ValueError("Phase 3 rankings must contain scores for every feature in the Phase 2 tree.")
    ranks = scores.rank(ascending=False, method="average")
    correlations = scores.corr(method="spearman")
    sorted_gini = gini.sort_values(ascending=False, kind="stable")

    comparison = {}
    for method in scores.columns[1:]:
        overlap = {}
        for k in TOP_COUNTS:
            other_features = set(scores[method].nlargest(k).index)
            shared = [feature for feature in sorted_gini.index[:k] if feature in other_features]
            overlap[k] = {"overlap_count": len(shared), "shared_features": shared}
        comparison[method] = overlap

    ranking = [
        {
            "feature": feature,
            "gini_importance": float(raw_gini[feature]),
            "ranks": ranks.loc[feature].to_dict(),
        }
        for feature in sorted_gini.index
    ]
    report = {
        "tree_parameters": tree_params,
        "importance_method": "Normalized weighted Gini impurity decrease on the Phase 2 training tree",
        "rank_ties": "average",
        "zero_tolerance_for_ranking": ZERO_TOLERANCE,
        "features_with_nonzero_importance": int((gini > 0).sum()),
        "top_5_importance_share": float(sorted_gini.iloc[:5].sum()),
        "spearman_rank_correlations": correlations.to_dict(),
        "gini_top_k_overlap": comparison,
        "gini_ranking": ranking,
    }
    results_path = RESULTS_DIR / "feature_ranking_gini.json"
    results_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plots(sorted_gini, correlations)

    print(f"Ranked {len(ranking)} features. {report['features_with_nonzero_importance']} had measurable Gini importance.")
    print(f"Top five account for {report['top_5_importance_share']:.1%} of weighted impurity reduction.")
    for feature, importance in sorted_gini.iloc[:5].items():
        print(f"  {feature}: {importance:.2%}")
    for method, overlap in comparison.items():
        print(f"{method}: ρ = {correlations.loc['gini', method]:.3f}, top-10 overlap = {overlap[10]['overlap_count']}/10")
    print(f"Metrics saved to {results_path}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
