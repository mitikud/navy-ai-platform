import numpy as np


def mean_squared_error(y_true, y_pred):

    actual = np.asarray(y_true, dtype=float)

    predicted = np.asarray(y_pred, dtype=float)

    return float(
        np.mean((actual - predicted) ** 2)
    )


def main() -> None:

    actual = [100, 200, 300]

    predicted = [120, 180, 350]

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    print("MSE:", mse)

    print("RMSE:", rmse)


if __name__ == "__main__":
    main()