import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression


def calculate_vif(
    X: pd.DataFrame
) -> pd.DataFrame:

    if X.shape[1] < 2:
        raise ValueError(
            "At least two features are required"
        )

    results = []

    for column in X.columns:

        target = X[column]

        predictors = X.drop(
            columns=[column]
        )

        if target.nunique() <= 1:

            vif = np.nan

        else:

            model = LinearRegression()

            model.fit(predictors, target)

            r_squared = model.score(
                predictors,
                target
            )

            vif = (
                np.inf
                if r_squared >= 1 - 1e-12
                else 1 / (1 - r_squared)
            )

        results.append({
            "feature": column,
            "vif": vif
        })

    return pd.DataFrame(results)


def main() -> None:

    X = pd.DataFrame({
        "checking_balance": [
            1000, 5000, 2000, 7000, 3000, 9000
        ],
        "savings_balance": [
            5000, 2000, 8000, 1000, 6000, 4000
        ],
        "credit_score": [
            650, 700, 680, 750, 720, 800
        ]
    })

    X["total_balance"] = (
        X["checking_balance"]
        + X["savings_balance"]
    )

    print("VIF before removing redundant feature:")
    print(calculate_vif(X))

    X = X.drop(columns=["total_balance"])

    print("\nVIF after removal:")
    print(calculate_vif(X))


if __name__ == "__main__":
    main()