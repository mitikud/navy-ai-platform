from pathlib import Path

import numpy as np
import pandas as pd

from navy_ai.linear_regression_engine import (
    LinearRegressionEngine
)

from navy_ai.regression_models import (
    RegressionConfig,
    RegressionMethod
)


def main():

    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "historical_amount": rng.normal(
            500, 100, 2000
        ),

        "transaction_count": rng.integers(
            1, 20, 2000
        ),

        "random_noise": rng.normal(
            0, 1, 2000
        )
    })

    y = (
        0.7 * X["historical_amount"]
        + 5 * X["transaction_count"]
        + 20
        + rng.normal(0, 10, len(X))
    )

    X_train = X.iloc[:1600]

    y_train = y.iloc[:1600]

    X_validation = X.iloc[1600:]

    y_validation = y.iloc[1600:]

    output = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "regression"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    for method in RegressionMethod:

        config = RegressionConfig(
            method=method,
            alpha=0.1,
            l1_ratio=0.5,
            standardize=True,
            max_iterations=5000
        )

        model = LinearRegressionEngine(
            config
        )

        model.fit(
            X_train,
            y_train
        )

        metrics = model.evaluate(
            X_validation,
            y_validation
        )

        print("\nMethod:", method.value)

        print("Coefficients:", model.coefficients)

        print("Intercept:", model.intercept)

        print("MAE:", metrics.mae)

        print("RMSE:", metrics.rmse)

        print("R-squared:", metrics.r_squared)

        print(
            "Converged:",
            model.training_result.converged
        )

        summaries.append({
            "method": method.value,
            **metrics.model_dump(),
            "converged": (
                model.training_result.converged
            )
        })

        model.coefficient_report().to_csv(
            output / f"{method.value}_coefficients.csv",
            index=False
        )

        model.residual_report(
            X_validation,
            y_validation
        ).to_csv(
            output / f"{method.value}_residuals.csv",
            index=False
        )

    comparison = pd.DataFrame(
        summaries
    ).sort_values("rmse")

    comparison.to_csv(
        output / "regression_comparison.csv",
        index=False
    )

    print("\nREGRESSION COMPARISON")

    print(
        comparison[
            [
                "method",
                "mae",
                "rmse",
                "r_squared",
                "converged"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()