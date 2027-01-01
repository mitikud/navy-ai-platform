import numpy as np


def mse_gradient(X, y, weights, bias):

    predictions = X @ weights + bias

    error = predictions - y

    dw = 2 * X.T @ error / len(y)

    db = 2 * np.mean(error)

    return dw, db


def main():

    X = np.array([
        [1.0],
        [2.0],
        [3.0]
    ])

    y = np.array([2.0, 4.0, 6.0])

    weights = np.array([0.0])

    bias = 0.0

    dw, db = mse_gradient(
        X, y, weights, bias
    )

    print("Weight gradient:", dw)

    print("Bias gradient:", db)


if __name__ == "__main__":
    main()