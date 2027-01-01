import numpy as np


def main():

    X = np.array([
        [1., 2.],
        [2., 1.],
        [3., 4.],
        [4., 2.],
        [5., 3.]
    ])

    weights = np.array([2., 3.])

    bias = 5.0

    predictions = X @ weights + bias

    print("Features:", X.shape)
    print("Weights:", weights.shape)
    print("Predictions:", predictions)


if __name__ == "__main__":
    main()