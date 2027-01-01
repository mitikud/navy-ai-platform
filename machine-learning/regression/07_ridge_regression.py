import numpy as np


def main():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(200, 3))

    y = X @ np.array([3., 2., 0.]) + 5

    X_centered = X - X.mean(axis=0)

    y_centered = y - y.mean()

    alpha = 0.1

    n, p = X.shape

    weights = np.linalg.solve(
        X_centered.T @ X_centered
        + n * alpha * np.eye(p),
        X_centered.T @ y_centered
    )

    bias = y.mean() - X.mean(axis=0) @ weights

    print("Weights:", weights)
    print("Bias:", bias)


if __name__ == "__main__":
    main()