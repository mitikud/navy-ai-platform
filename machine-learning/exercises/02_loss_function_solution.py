import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from navy_ai.loss_models import (
    LossConfig,
    LossType
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)


def load_labels(directory, partition):

    df = pd.read_csv(
        directory / f"y_{partition}.csv",
        index_col="transaction_id"
    )

    if not df.index.is_unique:
        raise ValueError(
            "Duplicate transaction identifiers"
        )

    labels = df["is_fraud"]

    if not labels.isin([0, 1]).all():
        raise ValueError(
            "Invalid fraud labels"
        )

    if labels.empty:
        raise ValueError(
            "Empty target partition"
        )

    return labels


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    y_train = load_labels(
        args.dataset_dir,
        "train"
    )

    y_validation = load_labels(
        args.dataset_dir,
        "validation"
    )

    if set(y_train.index) & set(
        y_validation.index
    ):
        raise ValueError(
            "Training and validation overlap"
        )

    fraud_prior = float(
        y_train.mean()
    )

    actual = y_validation.to_numpy(
        dtype=float
    )

    scenarios = {
        "prior_baseline": np.full(
            len(actual),
            fraud_prior
        ),

        "uninformative": np.full(
            len(actual),
            0.5
        ),

        # Demonstration only.
        # These predictions use actual labels.
        "oracle_demo": np.where(
            actual == 1,
            0.9,
            0.1
        ),

        "reversed_oracle_demo": np.where(
            actual == 1,
            0.1,
            0.9
        )
    }

    engine = LossFunctionEngine(
        LossConfig(
            loss_type=(
                LossType.BINARY_CROSS_ENTROPY
            )
        )
    )

    results = []

    for name, probabilities in scenarios.items():

        report = engine.evaluate(
            actual,
            probabilities
        )

        results.append({
            "scenario": name,

            "label_dependent_demo": (
                "oracle" in name
            ),

            "sample_count": report.sample_count,

            "binary_cross_entropy": report.loss,

            # MSE on binary probability predictions
            # is also called the Brier score.
            "brier_score": (
                LossFunctionEngine.mse(
                    actual,
                    probabilities
                )
            )
        })

    comparison = pd.DataFrame(
        results
    ).sort_values(
        "binary_cross_entropy"
    )

    output = (
        args.dataset_dir
        / "loss_analysis"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        output / "loss_comparison.csv",
        index=False
    )

    metadata = {
        "training_rows": len(y_train),

        "validation_rows": len(y_validation),

        "training_fraud_prior": fraud_prior,

        "validation_fraud_prevalence": float(
            y_validation.mean()
        ),

        "oracle_warning": (
            "Oracle scenarios use actual labels "
            "and are mathematical demonstrations only."
        )
    }

    (
        output / "metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nFraud probability loss comparison:")

    print(
        comparison.to_string(index=False)
    )

    print("\nOutput directory:", output)


if __name__ == "__main__":
    main()