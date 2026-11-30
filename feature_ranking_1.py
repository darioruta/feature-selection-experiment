"""Rank single-feature decision trees and evaluate the top-k feature subsets."""

import json

import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from decision_tree import PLOTS_DIR, RESULTS_DIR, load_splits


def fit_and_score(feature_names, splits, tree_params):
    """Fit a fresh tree on the training rows and score each split by AP."""
    train_features, train_target = splits["train"]
    model = DecisionTreeClassifier(**tree_params)
    model.fit(train_features[feature_names], train_target)

    scores = {}
    for split_name, (features, target) in splits.items():
        probabilities = model.predict_proba(features[feature_names])[:, 1]
        scores[split_name] = float(average_precision_score(target, probabilities))
    return scores


def validation_ap(result):
    return result["average_precision"]["validation"]


def save_plots(ranking, top_k_results, best_subset, baseline):
    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 14), layout="constrained")
    ax.barh(
        [result["feature"] for result in ranking],
        [validation_ap(result) for result in ranking],
        color="#147d64",
        height=0.72,
    )
    ax.invert_yaxis()
    ax.axvline(baseline, color="0.4", linestyle="--", label=f"Baseline ({baseline:.1%} positives)")
    ax.set(title="Single-feature decision tree ranking", xlabel="Validation average precision", xlim=(0, None))
    ax.tick_params(axis="y", labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.90")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    fig.savefig(PLOTS_DIR / "univariate_feature_ranking.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    k_values = [result["k"] for result in top_k_results]
    best_k = best_subset["k"]
    ax.axvspan(best_k - 0.5, best_k + 0.5, color="#147d64", alpha=0.12)
    for split_name, color in [("train", "#475569"), ("validation", "#147d64"), ("test", "#bd5021")]:
        scores = [result["average_precision"][split_name] for result in top_k_results]
        ax.plot(k_values, scores, color=color, label=split_name.title(), linewidth=1.8)
    ax.scatter(best_k, validation_ap(best_subset), color="#147d64", edgecolor="white", s=60, zorder=4)
    ax.set(
        title=f"Average precision by feature count · Best validation k = {best_k}",
        xlabel="Number of top-ranked features",
        ylabel="Average precision",
        xticks=[1, *range(10, len(k_values), 10), len(k_values)],
        xlim=(0.5, len(k_values) + 0.5),
        ylim=(0, None),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.90")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", ncols=3)
    fig.savefig(PLOTS_DIR / "univariate_top_k_performance.png", dpi=160)
    plt.close(fig)


def main():
    tuning_path = RESULTS_DIR / "decision_tree_metrics.json"
    if not tuning_path.is_file():
        raise SystemExit("Run python -m decision_tree first to generate the Phase 2 metrics.")
    tuning_results = json.loads(tuning_path.read_text(encoding="utf-8"))
    tree_params = tuning_results["best_trial"]["parameters"]
    splits = load_splits()
    train_features, _ = splits["train"]
    dataset_order = list(train_features.columns)

    ranking = []
    for feature in dataset_order:
        scores = fit_and_score([feature], splits, tree_params)
        ranking.append({"feature": feature, "average_precision": scores})
    # Validation determines the ranking. Ties keep the original column order.
    ranking.sort(key=validation_ap, reverse=True)
    ranked_features = [result["feature"] for result in ranking]

    top_k_results = []
    for k in range(1, len(ranked_features) + 1):
        selected = set(ranked_features[:k])
        # Keep the input column order consistent with the Phase 2 tree.
        feature_names = [feature for feature in dataset_order if feature in selected]
        scores = fit_and_score(feature_names, splits, tree_params)
        top_k_results.append({"k": k, "features": feature_names, "average_precision": scores})
    # Validation also selects k. Since the list is ascending, ties favor fewer features.
    best_subset = max(top_k_results, key=validation_ap)
    baseline = float(splits["validation"][1].mean())

    results = {
        "tree_parameters": tree_params,
        "selection_split": "validation",
        "validation_ap_baseline": baseline,
        "single_feature_ranking": ranking,
        "top_k_results": top_k_results,
        "best_k": best_subset["k"],
    }
    results_path = RESULTS_DIR / "feature_ranking_1.json"
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plots(ranking, top_k_results, best_subset, baseline)

    print(f"Ranked {len(ranking)} single-feature trees by validation AP (baseline {baseline:.4f}).")
    for rank, result in enumerate(ranking[:5], start=1):
        print(f"{rank:>2}. {result['feature']}  {validation_ap(result):.4f}")

    print(f"\n{'Subset':<24} {'Train AP':>10} {'Validation AP':>14} {'Test AP':>10}")
    for label, result in [("Best by validation", best_subset), ("All features", top_k_results[-1])]:
        scores = result["average_precision"]
        subset_label = f"{label} (k={result['k']})"
        print(f"{subset_label:<24} {scores['train']:10.4f} {scores['validation']:14.4f} {scores['test']:10.4f}")
    print(f"\nMetrics saved to {results_path}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
