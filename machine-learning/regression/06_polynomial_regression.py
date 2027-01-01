import numpy as np


def main():

    X = np.linspace(-3, 3, 100)

    y = 2 + 3 * X + 4 * X ** 2

    design = np.column_stack([
        np.ones(len(X)),
        X,
        X ** 2
    ])

    parameters = np.linalg.lstsq(
        design,
        y,
        rcond=None
    )[0]

    print("Parameters:", parameters)

    x_new = 2.0

    prediction = np.array([
        1,
        x_new,
        x_new ** 2
    ]) @ parameters

    print("Prediction:", prediction)


if __name__ == "__main__":
    main()