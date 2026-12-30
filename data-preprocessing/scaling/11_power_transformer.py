import numpy as np
import pandas as pd

from sklearn.preprocessing import PowerTransformer


def main() -> None:

    rng = np.random.default_rng(42)

    train = pd.DataFrame({
        "amount": rng.lognormal(5, 1.2, 1000),

        "balance_change": (
            rng.lognormal(4, 1.0, 1000) - 100
        )
    })

    test = pd.DataFrame({
        "amount": [100, 500, 10000],

        "balance_change": [-200, 0, 5000]
    })

    transformer = PowerTransformer(
        method="yeo-johnson",
        standardize=True
    )

    X_train = transformer.fit_transform(train)

    X_test = transformer.transform(test)

    print("Learned lambdas:")
    print(transformer.lambdas_)

    print("\nTraining mean:")
    print(X_train.mean(axis=0))

    print("\nTraining standard deviation:")
    print(X_train.std(axis=0))

    print("\nTransformed testing data:")
    print(X_test.round(4))

    restored = transformer.inverse_transform(
        X_test
    )

    np.testing.assert_allclose(
        restored,
        test.to_numpy(),
        atol=1e-6
    )


if __name__ == "__main__":
    main()