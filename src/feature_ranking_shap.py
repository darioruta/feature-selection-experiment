"""Explain the full decision tree with SHAP and compare its feature rankings."""

import json

import matplotlib.pyplot as plt
import numpy as np
import shap
from scipy.stats import rankdata, spearmanr
from sklearn.tree import DecisionTreeClassifier

from data.generate_dataset import RANDOM_SEED
from src.decision_tree import PLOTS_DIR, RESULTS_DIR, load_splits
from src.feature_ranking_1 import load_tree_params


UNIVARIATE_REPORTS = {
    "fixed": "feature_ranking_1.json",
    "tuned": "feature_ranking_1_tuned.json",
}
TOP_COUNTS = (5, 10, 15)


def compare_rankings(ranking):
    """Match rows by feature name and compare the orders on the same validation set."""
    comparison = {}
    shap_scores = [row["mean_abs_shap"] for row in ranking]
    for method, filename in UNIVARIATE_REPORTS.items():
        path = RESULTS_DIR / filename
        if not path.is_file():
            command = "python -m src.feature_ranking_1" if method == "fixed" else "python -m src.feature_ranking_1 --tuned"
            raise SystemExit(f"Run {command} first to generate {filename}.")
        report = json.loads(path.read_text(encoding="utf-8"))
        univariate = report["single_feature_ranking"]
        by_feature = {row["feature"]: (rank, row) for rank, row in enumerate(univariate, start=1)}
        for row in ranking:
            rank, univariate_row = by_feature[row["feature"]]
            row[f"univariate_{method}"] = {
                "rank": rank,
                "validation_ap": univariate_row["average_precision"]["validation"],
            }

        univariate_scores = [row[f"univariate_{method}"]["validation_ap"] for row in ranking]
        # Correlating the scores by rank automatically gives tied scores an average rank.
        correlation = float(spearmanr(shap_scores, univariate_scores).statistic)
        top_k = {}
        for k in TOP_COUNTS:
            shared = [row["feature"] for row in ranking[:k] if row[f"univariate_{method}"]["rank"] <= k]
            top_k[k] = {"overlap_count": len(shared), "shared_features": shared}
        comparison[method] = {"spearman_rho": correlation, "top_k_overlap": top_k}
    return comparison


def save_shap_plots(explanation, top_columns, example_position):
    # The full 60-feature order is in the JSON. Show the top 15 in the global plots.
    top_explanation = explanation[:, top_columns]
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    shap.plots.bar(top_explanation, max_display=len(top_columns), ax=ax, show=False)
    ax.set_title("Global SHAP importance · Positive class")
    fig.savefig(PLOTS_DIR / "shap_bar.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    np.random.seed(RANDOM_SEED)
    shap.plots.beeswarm(top_explanation, max_display=len(top_columns), ax=ax, plot_size=None, show=False)
    ax.set_title("SHAP contributions across validation rows")
    ax.set_xlabel("Contribution to the model’s class-1 probability")
    fig.savefig(PLOTS_DIR / "shap_beeswarm.png", dpi=160)
    plt.close(fig)

    plt.figure()
    shap.plots.waterfall(explanation[example_position], max_display=8, show=False)
    fig = plt.gcf()
    fig.savefig(PLOTS_DIR / "shap_waterfall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_rank_comparison(ranking, comparison):
    shap_ranks = np.array([row["shap_rank"] for row in ranking])
    zero_scores = np.array([row["mean_abs_shap"] == 0 for row in ranking])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    ticks = [1, *range(10, len(ranking) + 1, 10)]
    for ax, method in zip(axes, UNIVARIATE_REPORTS, strict=True):
        univariate_scores = np.array([row[f"univariate_{method}"]["validation_ap"] for row in ranking])
        univariate_ranks = rankdata(-univariate_scores)
        ax.plot([1, len(ranking)], [1, len(ranking)], color="0.55", linestyle="--", linewidth=1)
        ax.scatter(univariate_ranks[~zero_scores], shap_ranks[~zero_scores], color="#147d64", s=24, label="Nonzero SHAP")
        ax.scatter(univariate_ranks[zero_scores], shap_ranks[zero_scores], color="#a4afb9", s=24, label="Zero SHAP")
        for position in sorted({0, int(np.argmin(univariate_ranks))}):
            ax.annotate(
                ranking[position]["feature"], (univariate_ranks[position], shap_ranks[position]),
                xytext=(6, -10 if position == 0 else -21), textcoords="offset points", fontsize=8,
            )
        stats = comparison[method]
        overlap = stats["top_k_overlap"][10]["overlap_count"]
        ax.set(
            title=f"{method.title()} univariate settings\nSpearman ρ = {stats['spearman_rho']:.2f} · Top 10 overlap {overlap}/10",
            xlabel="Univariate validation AP rank",
            xlim=(0, len(ranking) + 1), ylim=(len(ranking) + 1, 0), xticks=ticks, yticks=ticks,
        )
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("SHAP rank (ties averaged)")
    axes[0].legend(loc="lower left", frameon=False)
    fig.savefig(PLOTS_DIR / "shap_rank_comparison.png", dpi=160)
    plt.close(fig)


def main():
    tree_params = load_tree_params()
    splits = load_splits()
    train_features, train_target = splits["train"]
    val_features, val_target = splits["validation"]
    model = DecisionTreeClassifier(**tree_params)
    model.fit(train_features, train_target)

    # Without a separate background dataset, Tree SHAP uses the tree's training paths.
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    positive_class = model.classes_.tolist().index(1)
    explanation = explainer(val_features)[:, :, positive_class]
    probabilities = model.predict_proba(val_features)[:, positive_class]
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    if not np.allclose(reconstructed, probabilities, atol=1e-8, rtol=0):
        raise ValueError("Class-1 SHAP values did not reconstruct the model probabilities.")

    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    order = np.argsort(-mean_abs_shap, kind="stable")
    ranks = rankdata(-mean_abs_shap)
    split_columns = set(model.tree_.feature[model.tree_.feature >= 0])
    ranking = [
        {
            "feature": val_features.columns[index],
            "shap_rank": float(ranks[index]),
            "mean_abs_shap": float(mean_abs_shap[index]),
            "used_in_tree": index in split_columns,
        }
        for index in order
    ]
    comparison = compare_rankings(ranking)

    # Choose an actual positive with a typical model score for the local explanation.
    positive_rows = np.flatnonzero(val_target.to_numpy() == 1)
    positive_scores = probabilities[positive_rows]
    example_position = int(positive_rows[np.argmin(np.abs(positive_scores - np.median(positive_scores)))])
    nonzero_count = int(np.count_nonzero(mean_abs_shap))
    report = {
        "tree_parameters": tree_params,
        "shap": {
            "feature_perturbation": explainer.feature_perturbation,
            "explained_split": "validation",
            "validation_rows": len(val_features),
            "positive_class": 1,
            "base_probability": float(explanation.base_values[0]),
            "max_probability_reconstruction_error": float(np.max(np.abs(reconstructed - probabilities))),
            "features_with_nonzero_mean_abs_shap": nonzero_count,
            "rank_ties": "average",
        },
        "waterfall_example": {
            "selection": "Actual positive closest to the median model probability among validation positives",
            "dataset_row_index": int(val_features.index[example_position]),
            "actual_class": int(val_target.iloc[example_position]),
            "predicted_class_1_probability": float(probabilities[example_position]),
        },
        "ranking_comparison": comparison,
        "shap_ranking": ranking,
    }
    results_path = RESULTS_DIR / "feature_ranking_shap.json"
    results_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_shap_plots(explanation, order[:max(TOP_COUNTS)], example_position)
    save_rank_comparison(ranking, comparison)

    print(f"Explained {len(val_features):,} validation rows. {nonzero_count}/{len(ranking)} features had nonzero SHAP values.")
    print("Top five SHAP features", ", ".join(row["feature"] for row in ranking[:5]))
    for method, stats in comparison.items():
        overlap = stats["top_k_overlap"][10]
        print(f"{method.title()} univariate: ρ = {stats['spearman_rho']:.3f}, top-10 overlap = {overlap['overlap_count']}/10")
    print(f"Metrics saved to {results_path}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
