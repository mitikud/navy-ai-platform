import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from sklearn.preprocessing import StandardScaler

from navy_ai.optimization_engine import (
    OptimizationEngine
)

from navy_ai.optimization_models import (
    OptimizationConfig,
    OptimizerType,
    ObjectiveType
)

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)


def load_partition(directory, partition):

    X = pd.read_csv(
        directory / f"X_{partition}.csv",
        index_col="transaction_id"
    )

    y_frame = pd.read_csv(
        directory / f"y_{partition}.csv",
        index_col="transaction_id"
    )

    if not X.index.is_unique:

        raise ValueError(
            "Duplicate feature transaction IDs"
        )

    if not y_frame.index.is_unique:

        raise ValueError(
            "Duplicate target transaction IDs"
        )

    if not X.index.equals(y_frame.index):

        raise ValueError(
            "Feature and target indexes differ"
        )

    if X.empty or y_frame.empty:

        raise ValueError(
            "Empty dataset partition"
        )

    forbidden = {
        "is_fraud",
        "transaction_id",
        "customer_id",
        "timestamp"
    }

    if forbidden.intersection(X.columns):

        raise ValueError(
            "Forbidden feature detected"
        )

    y = y_frame["is_fraud"]

    if not y.isin([0, 1]).all():

        raise ValueError(
            "Invalid binary labels"
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite feature values"
        )

    return X, y


def validate_partitions(partitions):

    names = list(partitions)

    expected_columns = partitions[
        names[0]
    ][0].columns.tolist()

    seen_ids = set()

    for name in names:

        X, y = partitions[name]

        if X.columns.tolist() != expected_columns:

            raise ValueError(
                "Feature schema mismatch"
            )

        current_ids = set(X.index)

        if current_ids.intersection(seen_ids):

            raise ValueError(
                "Dataset partitions overlap"
            )

        seen_ids.update(current_ids)

        if y.nunique() != 2:

            raise ValueError(
                f"{name} must contain both classes"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    partitions = {
        name: load_partition(
            args.dataset_dir,
            name
        )
        for name in [
            "train",
            "validation",
            "test"
        ]
    }

    validate_partitions(partitions)

    X_train, y_train = partitions["train"]

    X_validation, y_validation = (
        partitions["validation"]
    )

    X_test, y_test = partitions["test"]

    feature_names = X_train.columns.tolist()

    # Fit only on training data.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_validation_scaled = scaler.transform(
        X_validation
    )

    candidates = []

    histories = []

    results = {}

    for optimizer in OptimizerType:

        config = OptimizationConfig(
            optimizer=optimizer,
            objective=ObjectiveType.BINARY_CROSS_ENTROPY,
            learning_rate=0.01,
            epochs=100,
            batch_size=128,
            patience=10,
            gradient_clip_norm=5.0,
            random_state=42
        )

        engine = OptimizationEngine(config)

        result = engine.fit(
            X_train_scaled,
            y_train.to_numpy(),
            X_validation_scaled,
            y_validation.to_numpy()
        )

        results[optimizer.value] = result

        validation_logits = (
            HypothesisEngine.linear(
                X_validation_scaled,
                result.weights,
                result.bias
            )
        )

        validation_probabilities = (
            HypothesisEngine.sigmoid(
                validation_logits
            )
        )

        validation_loss = (
            LossFunctionEngine
            .binary_cross_entropy_from_logits(
                y_validation,
                validation_logits
            )
        )

        candidates.append({
            "optimizer": optimizer.value,
            "validation_bce": validation_loss,
            "validation_average_precision": (
                average_precision_score(
                    y_validation,
                    validation_probabilities
                )
            ),
            "epochs": result.epochs_completed,
            "best_epoch": result.best_epoch,
            "stop_reason": result.stop_reason.value
        })

        for record in result.history:

            histories.append({
                "optimizer": optimizer.value,
                **record.model_dump()
            })

    comparison = pd.DataFrame(
        candidates
    ).sort_values(
        "validation_bce"
    )

    best_optimizer = comparison.iloc[0][
        "optimizer"
    ]

    best_result = results[best_optimizer]

    # Evaluate the selected candidate only.
    X_test_scaled = scaler.transform(X_test)

    test_logits = HypothesisEngine.linear(
        X_test_scaled,
        best_result.weights,
        best_result.bias
    )

    test_probabilities = (
        HypothesisEngine.sigmoid(
            test_logits
        )
    )

    threshold = 0.5

    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    test_report = {
        "selected_optimizer": best_optimizer,

        "threshold": threshold,

        "test_samples": len(y_test),

        "fraud_prevalence": float(
            y_test.mean()
        ),

        "binary_cross_entropy": (
            LossFunctionEngine
            .binary_cross_entropy_from_logits(
                y_test,
                test_logits
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_test,
                test_probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_test,
                test_probabilities
            )
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        )
    }

    output = (
        args.dataset_dir
        / "optimization"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        output / "optimizer_comparison.csv",
        index=False
    )

    pd.DataFrame(histories).to_csv(
        output / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "feature": feature_names,
        "weight": best_result.weights
    }).to_csv(
        output / "learned_weights.csv",
        index=False
    )

    model_parameters = {
        "optimizer": best_optimizer,
        "feature_names": feature_names,
        "weights": list(best_result.weights),
        "bias": best_result.bias,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist()
    }

    (
        output / "model_parameters.json"
    ).write_text(
        json.dumps(
            model_parameters,
            indent=2
        ),
        encoding="utf-8"
    )

    (
        output / "test_report.json"
    ).write_text(
        json.dumps(
            test_report,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nOPTIMIZER COMPARISON")

    print(
        comparison.to_string(index=False)
    )

    print("\nSELECTED MODEL TEST REPORT")

    print(
        json.dumps(
            test_report,
            indent=2
        )
    )


if __name__ == "__main__":
    main()