import numpy as np


def linear_hypothesis(
    X: np.ndarray,
    weights: np.ndarray,
    bias: float
) -> np.ndarray:

    return X @ weights + bias


def main() -> None:

    X = np.array([
        [2, 1],
        [4, 0],
        [6, 1]
    ], dtype=float)

    weights = np.array([
        100,
        50
    ], dtype=float)

    predictions = linear_hypothesis(
        X,
        weights,
        bias=20
    )

    print("Input shape:", X.shape)

    print("Weight shape:", weights.shape)

    print("Predictions:", predictions)


if __name__ == "__main__":
    main()