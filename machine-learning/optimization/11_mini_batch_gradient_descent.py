import numpy as np


def main():

    rng = np.random.default_rng(42)

    X = rng.uniform(-2, 2, size=1000)

    y = 2 * X + 1

    w = 0.0
    b = 0.0

    batch_size = 32

    learning_rate = 0.01

    for _ in range(100):

        indices = rng.permutation(len(X))

        for start in range(0, len(X), batch_size):

            batch = indices[
                start:start + batch_size
            ]

            xb = X[batch]

            yb = y[batch]

            error = w * xb + b - yb

            dw = 2 * np.mean(error * xb)

            db = 2 * np.mean(error)

            w -= learning_rate * dw

            b -= learning_rate * db

    print("Weight:", w)

    print("Bias:", b)


if __name__ == "__main__":
    main()