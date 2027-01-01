import numpy as np


def gradient(parameters):

    w, b = parameters

    return np.array([
        2 * w,
        6 * b
    ])


def main():

    parameters = np.array([2.0, 3.0])

    grad = gradient(parameters)

    print("Gradient:", grad)

    print(
        "Gradient magnitude:",
        np.linalg.norm(grad)
    )

    print(
        "Descent direction:",
        -grad
    )


if __name__ == "__main__":
    main()