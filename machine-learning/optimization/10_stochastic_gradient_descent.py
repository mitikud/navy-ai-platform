import numpy as np


def main():

    rng = np.random.default_rng(42)

    X = np.array([1., 2., 3., 4., 5.])

    y = 2 * X + 1

    w = 0.0
    b = 0.0

    learning_rate = 0.01

    for _ in range(1000):

        for index in rng.permutation(len(X)):

            xi = X[index]

            yi = y[index]

            error = w * xi + b - yi

            dw = 2 * error * xi

            db = 2 * error

            w -= learning_rate * dw

            b -= learning_rate * db

    print("Weight:", w)

    print("Bias:", b)


if __name__ == "__main__":
    main()