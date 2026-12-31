import numpy as np


def sigmoid(z):

    z = np.asarray(z, dtype=float)

    result = np.empty_like(z)

    positive = z >= 0

    result[positive] = (
        1.0 / (1.0 + np.exp(-z[positive]))
    )

    exp_z = np.exp(z[~positive])

    result[~positive] = (
        exp_z / (1.0 + exp_z)
    )

    return result


def main() -> None:

    X = np.array([
        -3, -1, 0, 1, 3
    ], dtype=float)

    print("Linear:", X)

    print("Quadratic:", X ** 2)

    print("Sigmoid:", sigmoid(X))

    print("ReLU:", np.maximum(0, X))


if __name__ == "__main__":
    main()