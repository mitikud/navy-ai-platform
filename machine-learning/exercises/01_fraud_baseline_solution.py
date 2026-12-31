import argparse
import json

from pathlib import Path

import pandas as pd

from navy_ai.ml_models import (
    MLTask,
    BaselineStrategy,
    BaselineConfig
)

from navy_ai.baseline_engine import BaselineEngine


def load_partition(directory, name):

    X = pd.read_csv(
        directory / f"X_{name}.csv",
        index_col="transaction_id"
    )

    labels = pd.read_csv(
        directory / f"y_{name}.csv",
        index_col="transaction_id"
    )

    y = labels["is_fraud"]

    if not X.index.is_unique:

        raise ValueError(
            f"Duplicate transactions: {name}"
        )

    if not X.index.equals(y.index):

        raise ValueError(
            f"Target alignment failure: {name}"
        )

    return X, y


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    directory = args.dataset_dir

    X_train, y_train = load_partition(
        directory,
        "train"
    )

    X_validation, y_validation = load_partition(
        directory,
        "validation"
    )

    X_test, y_test = load_partition(
        directory,
        "test"
    )

    train_ids = set(X_train.index)

    validation_ids = set(X_validation.index)

    test_ids = set(X_test.index)

    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):

        raise ValueError(
            "Transaction overlap between partitions"
        )

    if not (
        X_train.columns.tolist()
        == X_validation.columns.tolist()
        == X_test.columns.tolist()
    ):

        raise ValueError(
            "Inconsistent partition schemas"
        )

    strategies = [
        BaselineStrategy.MOST_FREQUENT,
        BaselineStrategy.PRIOR,
        BaselineStrategy.STRATIFIED
    ]

    results = []

    engines = {}

    for strategy in strategies:

        engine = BaselineEngine(
            BaselineConfig(
                task=MLTask.CLASSIFICATION,
                strategy=strategy,
                random_state=42
            )
        )

        engine.fit(X_train, y_train)

        report = engine.evaluate(
            X_validation,
            y_validation
        )

        results.append({
            "strategy": strategy.value,
            **report.model_dump()
        })

        engines[strategy] = engine

    comparison = pd.DataFrame(results)

    # Use the prior model as a fixed reference.
    # It provides deterministic class probabilities.
    reference = engines[
        BaselineStrategy.PRIOR
    ]

    test_report = reference.evaluate(
        X_test,
        y_test
    )

    output = (
        directory
        / "baseline_evaluation"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        output / "validation_comparison.csv",
        index=False
    )

    (
        output / "test_report.json"
    ).write_text(
        test_report.model_dump_json(indent=2),
        encoding="utf-8"
    )

    (
        output / "model_metadata.json"
    ).write_text(
        json.dumps(
            reference.metadata(),
            indent=2
        ),
        encoding="utf-8"
    )

    predictions = reference.predict(X_test)

    probabilities = reference.predict_proba(
        X_test
    )

    pd.concat(
        [
            y_test.rename("actual"),
            predictions,
            probabilities
        ],
        axis=1
    ).to_csv(
        output / "test_predictions.csv"
    )

    print("\nValidation comparison:")

    print(comparison.to_string(index=False))

    print("\nReference test report:")

    print(
        test_report.model_dump_json(indent=2)
    )

    print("\nSUCCESS: Baseline evaluation")

    print("Output:", output)


if __name__ == "__main__":
    main()