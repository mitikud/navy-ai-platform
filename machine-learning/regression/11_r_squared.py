import numpy as np


def main():

    y = np.array([100., 200., 300., 400., 500.])

    predictions = np.array([
        110., 180., 290., 420., 480.
    ])

    ss_res = np.sum((y - predictions) ** 2)

    ss_total = np.sum((y - y.mean()) ** 2)

    r2 = 1 - ss_res / ss_total

    n = len(y)

    p = 1

    adjusted = 1 - (
        (1 - r2) * (n - 1)
        / (n - p - 1)
    )

    print("R-squared:", r2)

    print("Adjusted R-squared:", adjusted)


if __name__ == "__main__":
    main()