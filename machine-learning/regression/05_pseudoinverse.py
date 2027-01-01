import numpy as np


def main():

    X = np.array([
        [1., 1., 2.],
        [1., 2., 4.],
        [1., 3., 6.],
        [1., 4., 8.]
    ])

    y = np.array([3., 5., 7., 9.])

    print("Matrix shape:", X.shape)

    print("Matrix rank:", np.linalg.matrix_rank(X))

    parameters = np.linalg.pinv(X) @ y

    predictions = X @ parameters

    print("Parameters:", parameters)

    print("Predictions:", predictions)


if __name__ == "__main__":
    main()