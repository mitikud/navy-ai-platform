import numpy as np


def mean_absolute_error(y_true, y_pred):

    actual = np.asarray(y_true, dtype=float)

    predicted = np.asarray(y_pred, dtype=float)

    return float(
        np.mean(np.abs(actual - predicted))
    )


def main() -> None:

    actual = [100, 200, 300]

    predicted = [120, 180, 350]

    loss = mean_absolute_error(
        actual,
        predicted
    )

    print("MAE:", loss)


if __name__ == "__main__":
    main()