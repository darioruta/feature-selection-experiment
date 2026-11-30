"""Generate a reproducible, imbalanced binary classification dataset."""

import argparse
import csv
from pathlib import Path

from sklearn.datasets import make_classification


RANDOM_SEED = 42
N_SAMPLES = 5_000
N_FEATURES = 60
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("synthetic_classification.csv")


def generate_dataset(output_path: Path) -> None:
    """Write 60 numeric features and a binary target to a CSV file."""
    features, target = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=8,
        n_redundant=8,
        weights=[0.95, 0.05],
        flip_y=0.0,
        random_state=RANDOM_SEED,
    )

    feature_names = [f"feature_{number:02d}" for number in range(1, N_FEATURES + 1)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow([*feature_names, "target"])
        for row, label in zip(features, target, strict=True):
            writer.writerow([*row.tolist(), int(label)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    args = parser.parse_args()
    generate_dataset(args.output)
    print(f"Wrote {N_SAMPLES:,} samples to {args.output}")


if __name__ == "__main__":
    main()
