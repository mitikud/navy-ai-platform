import numpy as np


def fit(X, y):

    x_mean = np.mean(X)
    y_mean = np.mean(y)

    denominator = np.sum(
        (X - x_mean) ** 2
    )

    if denominator == 0:
        raise ValueError("Constant input feature")

    weight = np.sum(
        (X - x_mean) * (y - y_mean)
    ) / denominator

    bias = y_mean - weight * x_mean

    return weight, bias


def main():

    X = np.array([1., 2., 3., 4., 5.])

    y = np.array([3., 5., 7., 9., 11.])

    weight, bias = fit(X, y)

    prediction = weight * 6 + bias

    print("Weight:", weight)
    print("Bias:", bias)
    print("Prediction:", prediction)


if __name__ == "__main__":
    main()