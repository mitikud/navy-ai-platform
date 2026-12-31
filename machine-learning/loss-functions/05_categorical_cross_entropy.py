import numpy as np


def softmax(logits):

    logits = np.asarray(
        logits,
        dtype=float
    )

    shifted = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=1,
        keepdims=True
    )


def categorical_cross_entropy(
    y_true,
    probabilities
):

    actual = np.asarray(
        y_true,
        dtype=int
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    correct_probabilities = probabilities[
        np.arange(len(actual)),
        actual
    ]

    correct_probabilities = np.clip(
        correct_probabilities,
        1e-15,
        1.0
    )

    return float(
        -np.mean(
            np.log(correct_probabilities)
        )
    )


def main() -> None:

    logits = np.array([
        [1.0, 2.0, 4.0, 0.5],
        [3.0, 1.0, 0.5, 0.2],
        [0.5, 4.0, 1.0, 0.1]
    ])

    # Integer class labels.
    actual = [2, 0, 1]

    probabilities = softmax(logits)

    loss = categorical_cross_entropy(
        actual,
        probabilities
    )

    print("Probabilities:")

    print(probabilities)

    print("\nProbability sums:")

    print(probabilities.sum(axis=1))

    print("\nCross-entropy:", loss)


if __name__ == "__main__":
    main()