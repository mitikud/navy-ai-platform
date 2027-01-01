import numpy as np


def soft_threshold(value, alpha):

    return np.sign(value) * max(
        abs(value) - alpha,
        0.0
    )


def main():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(200, 3))

    y = X @ np.array([3., 2., 0.]) + 5

    Xc = X - X.mean(axis=0)

    yc = y - y.mean()

    weights = np.zeros(X.shape[1])

    alpha = 0.1

    for _ in range(1000):

        previous = weights.copy()

        for j in range(X.shape[1]):

            residual = (
                yc - Xc @ weights
                + Xc[:, j] * weights[j]
            )

            rho = np.mean(
                Xc[:, j] * residual
            )

            denominator = np.mean(
                Xc[:, j] ** 2
            )

            weights[j] = (
                soft_threshold(rho, alpha)
                / denominator
                if denominator > 0
                else 0.0
            )

        if np.max(
            np.abs(weights - previous)
        ) < 1e-8:

            break

    bias = y.mean() - X.mean(axis=0) @ weights

    print("Weights:", weights)
    print("Bias:", bias)


if __name__ == "__main__":
    main()