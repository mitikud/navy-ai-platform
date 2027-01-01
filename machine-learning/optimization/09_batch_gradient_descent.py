import numpy as np


def main():

    X = np.array([1., 2., 3., 4., 5.])

    y = 2 * X + 1

    w = 0.0
    b = 0.0

    learning_rate = 0.01

    for _ in range(2000):

        error = w * X + b - y

        dw = 2 * np.mean(error * X)

        db = 2 * np.mean(error)

        w -= learning_rate * dw

        b -= learning_rate * db

    print("Weight:", w)

    print("Bias:", b)


if __name__ == "__main__":
    main()