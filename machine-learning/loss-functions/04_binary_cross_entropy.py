import numpy as np


def binary_cross_entropy(
    y_true,
    y_pred,
    epsilon=1e-15
):

    actual = np.asarray(
        y_true,
        dtype=float
    )

    predicted = np.asarray(
        y_pred,
        dtype=float
    )

    predicted = np.clip(
        predicted,
        epsilon,
        1.0 - epsilon
    )

    losses = -(
        actual * np.log(predicted)
        + (1.0 - actual)
        * np.log1p(-predicted)
    )

    return float(np.mean(losses))


def binary_cross_entropy_from_logits(
    y_true,
    logits
):

    actual = np.asarray(y_true, dtype=float)

    logits = np.asarray(logits, dtype=float)

    losses = (
        np.logaddexp(0.0, logits)
        - actual * logits
    )

    return float(np.mean(losses))


def main() -> None:

    actual = [1, 0, 1, 0]

    probabilities = [
        0.95, 0.10, 0.80, 0.20
    ]

    logits = [3.0, -2.0, 1.5, -1.5]

    print(
        "Probability BCE:",
        binary_cross_entropy(
            actual,
            probabilities
        )
    )

    print(
        "Logit BCE:",
        binary_cross_entropy_from_logits(
            actual,
            logits
        )
    )


if __name__ == "__main__":
    main()