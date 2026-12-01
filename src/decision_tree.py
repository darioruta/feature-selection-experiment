"""Tune and evaluate a Gini decision tree on the synthetic dataset."""

import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from data.generate_dataset import DEFAULT_OUTPUT, RANDOM_SEED


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MAX_DEPTHS = [3, 5, 8, None]
MIN_SAMPLES_LEAVES = [2, 10, 25]
CLASS_WEIGHTS = [None, "balanced"]


def load_splits():
    """Read the CSV and preserve class prevalence in a 60/20/20 split."""
    data = pd.read_csv(DEFAULT_OUTPUT)
    # The generated features are numeric and complete. Trees work on their original scale.
    features = data.drop(columns="target")
    target = data["target"]

    train_features, holdout_features, train_target, holdout_target = train_test_split(
        features, target, test_size=0.40, stratify=target, random_state=RANDOM_SEED,
    )
    val_features, test_features, val_target, test_target = train_test_split(
        holdout_features, holdout_target, test_size=0.50,
        stratify=holdout_target, random_state=RANDOM_SEED,
    )
    return {
        "train": (train_features, train_target),
        "validation": (val_features, val_target),
        "test": (test_features, test_target),
    }


def score_model(model, features, target):
    """Score the predicted probabilities for class 1."""
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "average_precision": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def save_plots(model, splits, trials, best_trial):
    """Save validation/test curves and one plot of the tuning results."""
    plt.switch_backend("Agg")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    pr_fig, pr_ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    roc_fig, roc_ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    for split_name, color in [("validation", "tab:blue"), ("test", "tab:orange")]:
        features, target = splits[split_name]
        probabilities = model.predict_proba(features)[:, 1]
        PrecisionRecallDisplay.from_predictions(
            target, probabilities, name=split_name.title(), ax=pr_ax, curve_kwargs={"color": color},
        )
        RocCurveDisplay.from_predictions(
            target, probabilities, name=split_name.title(), ax=roc_ax, curve_kwargs={"color": color},
        )

    # Stratification gives both holdout sets the same positive rate.
    positive_rate = splits["test"][1].mean()
    pr_ax.axhline(positive_rate, color="0.45", linestyle="--", label=f"Baseline ({positive_rate:.1%})")
    pr_ax.set_title("Selected tree · Precision–recall")
    pr_ax.legend(loc="upper right")
    pr_fig.savefig(PLOTS_DIR / "precision_recall.png", dpi=160)

    roc_ax.plot([0, 1], [0, 1], color="0.45", linestyle="--", label="Chance")
    roc_ax.set_title("Selected tree · ROC")
    roc_ax.legend(loc="lower right")
    roc_fig.savefig(PLOTS_DIR / "roc.png", dpi=160)

    tuning_fig, tuning_ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    tuning_ax.plot([0, 1], [0, 1], color="0.45", linestyle="--", label="Equal scores")
    tuning_ax.scatter(
        [trial["train"]["average_precision"] for trial in trials],
        [trial["validation"]["average_precision"] for trial in trials],
        alpha=0.7, label="Grid trials",
    )
    tuning_ax.scatter(
        best_trial["train"]["average_precision"], best_trial["validation"]["average_precision"],
        marker="*", s=160, color="tab:orange", label="Selected tree",
    )
    tuning_ax.set(
        title="Grid search · Train vs. validation",
        xlabel="Training average precision", ylabel="Validation average precision",
        xlim=(0, 1.02), ylim=(0, 1.02),
    )
    tuning_ax.legend(loc="upper left")
    tuning_fig.savefig(PLOTS_DIR / "tuning.png", dpi=160)
    plt.close(pr_fig)
    plt.close(roc_fig)
    plt.close(tuning_fig)


def main():
    splits = load_splits()
    train_features, train_target = splits["train"]
    val_features, val_target = splits["validation"]
    test_features, test_target = splits["test"]
    split_summary = {}
    for split_name, (_, target) in splits.items():
        split_summary[split_name] = {
            "samples": len(target),
            "positives": int(target.sum()),
            "positive_rate": float(target.mean()),
        }
        print(f"{split_name.title():10} {len(target):,} samples, {target.sum():,} positives ({target.mean():.1%})")

    fitted_trials = []
    best_trial = None
    best_model = None
    for depth, min_leaf, class_weight in product(MAX_DEPTHS, MIN_SAMPLES_LEAVES, CLASS_WEIGHTS):
        params = {
            "criterion": "gini",
            "max_depth": depth,
            "min_samples_leaf": min_leaf,
            "class_weight": class_weight,
            "random_state": RANDOM_SEED,
        }
        model = DecisionTreeClassifier(**params)
        model.fit(train_features, train_target)
        trial = {
            "parameters": params,
            "train": score_model(model, train_features, train_target),
            "validation": score_model(model, val_features, val_target),
        }
        fitted_trials.append((model, trial))
        # Keep the first trial if two validation AP scores tie.
        validation_ap = trial["validation"]["average_precision"]
        if best_trial is None or validation_ap > best_trial["validation"]["average_precision"]:
            best_trial = trial
            best_model = model

    # The winning configuration is fixed before scoring any candidate on test data.
    trials = []
    for model, trial in fitted_trials:
        trial["test"] = score_model(model, test_features, test_target)
        trials.append(trial)

    results = {
        "selection_metric": "validation.average_precision",
        "splits": split_summary,
        "best_trial": best_trial,
        "trials": trials,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "decision_tree_metrics.json"
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plots(best_model, splits, trials, best_trial)

    print(f"\nTried {len(trials)} configurations. Selected by validation average precision.")
    print("Selected parameters", best_trial["parameters"])
    print(f"\n{'Split':10} {'Average precision':>17} {'ROC AUC':>9} {'AP baseline':>12}")
    for split_name, summary in split_summary.items():
        scores = best_trial[split_name]
        print(
            f"{split_name.title():10} {scores['average_precision']:17.4f} "
            f"{scores['roc_auc']:9.4f} {summary['positive_rate']:12.4f}"
        )
    print(f"\nMetrics saved to {results_path}")
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
