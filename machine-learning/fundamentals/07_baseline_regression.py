import numpy as np

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def main() -> None:

    X_train = np.zeros((5, 1))

    y_train = np.array([
        100, 200, 300, 400, 500
    ])

    X_test = np.zeros((3, 1))

    y_test = np.array([
        600, 700, 800
    ])

    for strategy in ["mean", "median"]:

        model = DummyRegressor(
            strategy=strategy
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mse = mean_squared_error(
            y_test,
            predictions
        )

        print("\nStrategy:", strategy)

        print("Predictions:", predictions)

        print(
            "MAE:",
            mean_absolute_error(
                y_test,
                predictions
            )
        )

        print("MSE:", mse)

        print("RMSE:", np.sqrt(mse))

        print(
            "R2:",
            r2_score(y_test, predictions)
        )


if __name__ == "__main__":
    main()