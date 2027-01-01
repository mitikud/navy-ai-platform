from pathlib import Path

import numpy as np
import pandas as pd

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


def main():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(2000, 3)
    )

    true_weights = np.array([
        2.0,
        -3.0,
        0.5
    ])

    true_bias = 1.5

    y = (
        X @ true_weights
        + true_bias
        + rng.normal(
            0,
            0.1,
            size=len(X)
        )
    )

    X_train = X[:1600]
    y_train = y[:1600]

    X_validation = X[1600:]
    y_validation = y[1600:]

    output = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "optimization"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    histories = []

    for optimizer in OptimizerType:

        config = OptimizationConfig(
            optimizer=optimizer,
            objective=ObjectiveType.MSE,
            learning_rate=0.01,
            epochs=200,
            batch_size=64,
            patience=20,
            min_delta=1e-6,
            random_state=42
        )

        engine = OptimizationEngine(config)

        result = engine.fit(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        predictions = HypothesisEngine.linear(
            X_validation,
            result.weights,
            result.bias
        )

        validation_mse = LossFunctionEngine.mse(
            y_validation,
            predictions
        )

        print("\nOptimizer:", optimizer.value)

        print("Weights:", result.weights)

        print("Bias:", result.bias)

        print("Validation MSE:", validation_mse)

        print("Best epoch:", result.best_epoch)

        print(
            "Stopping reason:",
            result.stop_reason.value
        )

        summaries.append({
            "optimizer": optimizer.value,
            "validation_mse": validation_mse,
            "epochs": result.epochs_completed,
            "best_epoch": result.best_epoch,
            "stop_reason": result.stop_reason.value
        })

        for record in result.history:

            histories.append({
                "optimizer": optimizer.value,
                **record.model_dump()
            })

    pd.DataFrame(summaries).to_csv(
        output / "optimizer_comparison.csv",
        index=False
    )

    pd.DataFrame(histories).to_csv(
        output / "training_history.csv",
        index=False
    )

    print("\nReports saved to:", output)


if __name__ == "__main__":
    main()