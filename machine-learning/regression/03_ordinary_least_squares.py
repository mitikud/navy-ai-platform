import numpy as np


def main():

    X = np.array([1., 2., 3., 4., 5.])

    y = np.array([3., 5., 7., 9., 11.])

    design = np.column_stack([
        np.ones(len(X)),
        X
    ])

    parameters, _, rank, singular_values = (
        np.linalg.lstsq(
            design,
            y,
            rcond=None
        )
    )

    print("Bias:", parameters[0])
    print("Weight:", parameters[1])
    print("Matrix rank:", rank)
    print("Singular values:", singular_values)


if __name__ == "__main__":
    main()