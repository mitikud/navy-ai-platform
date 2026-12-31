import numpy as np


def huber_loss(
    y_true,
    y_pred,
    delta=1.0
):

    if delta <= 0:
        raise ValueError("Delta must be positive")

    actual = np.asarray(y_true, dtype=float)

    predicted = np.asarray(y_pred, dtype=float)

    error = np.abs(actual - predicted)

    quadratic = np.minimum(error, delta)

    linear = error - quadratic

    loss = (
        0.5 * quadratic ** 2
        + delta * linear
    )

    return float(np.mean(loss))


def main() -> None:

    actual = [100, 200, 300]

    predicted = [120, 180, 350]

    print(
        "Huber loss:",
        huber_loss(
            actual,
            predicted,
            delta=10
        )
    )


if __name__ == "__main__":
    main()