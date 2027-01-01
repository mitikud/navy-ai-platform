import numpy as np


def main():

    X = np.array([
        [1., 1.],
        [1., 2.],
        [1., 3.],
        [1., 4.]
    ])

    y = np.array([3., 5., 7., 9.])

    gram_matrix = X.T @ X

    right_side = X.T @ y

    parameters = np.linalg.solve(
        gram_matrix,
        right_side
    )

    print("Bias:", parameters[0])
    print("Weight:", parameters[1])


if __name__ == "__main__":
    main()