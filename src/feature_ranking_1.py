"""Rank single-feature decision trees and evaluate the top-k feature subsets."""

import argparse
import json
from itertools import product

import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from src.decision_tree import CLASS_WEIGHTS, MAX_DEPTHS, PLOTS_DIR, RESULTS_DIR, load_splits


TUNING_LEAF_SIZES = [2, 5, 10, 25, 50]


def score_ap(model, features, target):
    probabilities = model.predict_proba(features)[:, 1]
    return float(average_precision_score(target, probabilities))


def fit_and_score(feature_names, splits, tree_params):
    """Fit a fresh tree on the training rows and score each split by AP."""
    train_features, train_target = splits["train"]
    model = DecisionTreeClassifier(**tree_params)
    model.fit(train_features[feature_names], train_target)

    scores = {}
    for split_name, (features, target) in splits.items():
        scores[split_name] = score_ap(model, features[feature_names], target)
    return scores


def tune_and_score(feature_names, splits, grid):
    """Choose one configuration by validation AP, then report its split scores."""
    subset = {name: (features[feature_names], target) for name, (features, target) in splits.items()}
    train_features, train_target = subset["train"]
    val_features, val_target = subset["validation"]
    validation_scores = []
    best_ap = -1.0
    for params in grid:
        model = DecisionTreeClassifier(**params)
        model.fit(train_features, train_target)
        ap = score_ap(model, val_features, val_target)
        validation_scores.append(ap)
        # Ties keep the first configuration in the grid.
        if ap > best_ap:
            best_ap = ap
            best_params = params
            best_model = model

    test_features, test_target = subset["test"]
    return {
        "parameters": best_params,
        "average_precision": {
            "train": score_ap(best_model, train_features, train_target),
            "validation": best_ap,
            "test": score_ap(best_model, test_features, test_target),
        },
        "validation_ap_by_candidate": validation_scores,
    }


def validation_ap(result):
    return result["average_precision"]["validation"]


def top_feature_sets(dataset_order, ranking):
    ranked_features = [result["feature"] for result in ranking]
    for k in range(1, len(ranked_features) + 1):
        selected = set(ranked_features[:k])
        # Keep the input column order consistent with the Phase 2 tree.
        yield [feature for feature in dataset_order if feature in selected]


def save_ranking_plot(ranking, baseline, filename, title):
    fig, ax = plt.subplots(figsize=(8, 14), layout="constrained")
    ax.barh(
        [result["feature"] for result in ranking],
        [validation_ap(result) for result in ranking],
        color="#147d64",
        height=0.72,
    )
    ax.invert_yaxis()
    ax.axvline(baseline, color="0.4", linestyle="--", label=f"Baseline ({baseline:.1%} positives)")
    ax.set(title=title, xlabel="Validation average precision", xlim=(0, None))
    ax.tick_params(axis="y", labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.90")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    fig.savefig(PLOTS_DIR / filename, dpi=160)
    plt.close(fig)


def save_performance_plot(top_k_results, best_subset, filename, title, ymax=None):
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    k_values = [result["k"] for result in top_k_results]
    best_k = best_subset["k"]
    ax.axvspan(best_k - 0.5, best_k + 0.5, color="#147d64", alpha=0.12)
    for split_name, color in [("train", "#475569"), ("validation", "#147d64"), ("test", "#bd5021")]:
        scores = [result["average_precision"][split_name] for result in top_k_results]
        ax.plot(k_values, scores, color=color, label=split_name.title(), linewidth=1.8)
    ax.scatter(best_k, validation_ap(best_subset), color="#147d64", edgecolor="white", s=60, zorder=4)
    ax.set(
        title=f"{title} · Best validation k = {best_k}",
        xlabel="Number of top-ranked features",
        ylabel="Average precision",
        xticks=[1, *range(10, len(k_values), 10), len(k_values)],
        xlim=(0.5, len(k_values) + 0.5),
        ylim=(0, ymax),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.90")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", ncols=3)
    fig.savefig(PLOTS_DIR / filename, dpi=160)
    plt.close(fig)


def load_tree_params():
    tuning_path = RESULTS_DIR / "decision_tree_metrics.json"
    if not tuning_path.is_file():
        raise SystemExit("Run python -m src.decision_tree first to generate the Phase 2 metrics.")
    tuning_results = json.loads(tuning_path.read_text(encoding="utf-8"))
    return tuning_results["best_trial"]["parameters"]


def main():
    tree_params = load_tree_params()
    splits = load_splits()
    train_features, _ = splits["train"]
    dataset_order = list(train_features.columns)

    ranking = []
    for feature in dataset_order:
        scores = fit_and_score([feature], splits, tree_params)
        ranking.append({"feature": feature, "average_precision": scores})
    # Validation determines the ranking. Ties keep the original column order.
    ranking.sort(key=validation_ap, reverse=True)

    top_k_results = []
    for k, feature_names in enumerate(top_feature_sets(dataset_order, ranking), start=1):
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
    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_ranking_plot(
        ranking, baseline, "univariate_feature_ranking.png", "Single-feature decision tree ranking",
    )
    save_performance_plot(
        top_k_results, best_subset, "univariate_top_k_performance.png", "Average precision by feature count",
    )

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


def run_tuned(jobs):
    original_path = RESULTS_DIR / "feature_ranking_1.json"
    if not original_path.is_file():
        raise SystemExit("Run python -m src.feature_ranking_1 first to generate the original ranking.")
    original = json.loads(original_path.read_text(encoding="utf-8"))
    tree_params = load_tree_params()
    splits = load_splits()
    train_features, _ = splits["train"]
    dataset_order = list(train_features.columns)
    grid = [
        dict(tree_params, max_depth=depth, min_samples_leaf=leaf, class_weight=weight)
        for depth, leaf, weight in product(MAX_DEPTHS, TUNING_LEAF_SIZES, CLASS_WEIGHTS)
    ]

    print(f"Tuning {len(dataset_order)} single-feature trees across {len(grid)} configurations each.")
    single_results = Parallel(n_jobs=jobs)(
        delayed(tune_and_score)([feature], splits, grid) for feature in dataset_order
    )
    ranking = [
        {"feature": feature, **result}
        for feature, result in zip(dataset_order, single_results, strict=True)
    ]
    ranking.sort(key=validation_ap, reverse=True)
    original_ranks = {
        row["feature"]: rank for rank, row in enumerate(original["single_feature_ranking"], start=1)
    }
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank
        row["original_rank"] = original_ranks[row["feature"]]
    changed_count = sum(row["rank"] != row["original_rank"] for row in ranking)
    top_ten_overlap = sum(row["original_rank"] <= 10 for row in ranking[:10])

    feature_sets = list(top_feature_sets(dataset_order, ranking))
    fixed_results = []
    for k, feature_names in enumerate(feature_sets, start=1):
        scores = fit_and_score(feature_names, splits, tree_params)
        fixed_results.append({"k": k, "features": feature_names, "average_precision": scores})

    print(f"Tuning all {len(feature_sets)} top-k subsets across {len(grid)} configurations each.")
    tuned_scores = Parallel(n_jobs=jobs)(
        delayed(tune_and_score)(feature_names, splits, grid) for feature_names in feature_sets
    )
    tuned_results = [
        {"k": k, "features": feature_names, **result}
        for k, (feature_names, result) in enumerate(zip(feature_sets, tuned_scores, strict=True), start=1)
    ]
    best_fixed = max(fixed_results, key=validation_ap)
    best_tuned = max(tuned_results, key=validation_ap)
    baseline = float(splits["validation"][1].mean())
    report = {
        "selection_split": "validation",
        "validation_ap_baseline": baseline,
        "fixed_tree_parameters": tree_params,
        "tuning_grid": grid,
        "ranking_comparison": {"features_with_changed_rank": changed_count, "top_10_overlap": top_ten_overlap},
        "single_feature_ranking": ranking,
        "fixed_top_k_results": fixed_results,
        "best_fixed_k": best_fixed["k"],
        "tuned_top_k_results": tuned_results,
        "best_tuned_k": best_tuned["k"],
    }
    results_path = RESULTS_DIR / "feature_ranking_1_tuned.json"
    results_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_ranking_plot(
        ranking, baseline, "univariate_feature_ranking_tuned.png", "Tuned single-feature decision tree ranking",
    )
    save_performance_plot(
        fixed_results, best_fixed, "univariate_top_k_performance_new_ranking.png",
        "Average precision by feature count\nNew ranking, fixed tree settings", ymax=1,
    )
    save_performance_plot(
        tuned_results, best_tuned, "univariate_top_k_performance_new_ranking_plus_fine_tuning.png",
        "Average precision by feature count\nNew ranking, tuned tree settings", ymax=1,
    )

    print(f"\nRank changed for {changed_count} of {len(ranking)} features. Top-10 overlap: {top_ten_overlap}.")
    print(f"Highest-ranked tuned feature: {ranking[0]['feature']} (validation AP {validation_ap(ranking[0]):.4f}).")
    original_best = original["top_k_results"][original["best_k"] - 1]
    print(f"\n{'Experiment':<24} {'k':>3} {'Train AP':>10} {'Validation AP':>14} {'Test AP':>10}")
    for label, result in [("Original ranking", original_best), ("New ranking, fixed", best_fixed),
                          ("New ranking, tuned", best_tuned)]:
        scores = result["average_precision"]
        print(f"{label:<24} {result['k']:3} {scores['train']:10.4f} {scores['validation']:14.4f} {scores['test']:10.4f}")
    print(f"\nMetrics saved to {results_path}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuned", action="store_true", help="Run the tuned feature ranking and top-k comparisons")
    parser.add_argument("--jobs", type=int, default=4, help="Number of parallel tuning workers (default: 4)")
    args = parser.parse_args()
    if args.tuned:
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        run_tuned(args.jobs)
    else:
        main()
