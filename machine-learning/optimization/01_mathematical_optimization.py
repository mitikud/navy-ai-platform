import numpy as np


def objective(weight):

    return (weight - 3) ** 2


def main():

    weights = np.linspace(-10, 10, 1001)

    losses = objective(weights)

    index = np.argmin(losses)

    print("Optimal weight:", weights[index])
    print("Minimum loss:", losses[index])


if __name__ == "__main__":
    main()