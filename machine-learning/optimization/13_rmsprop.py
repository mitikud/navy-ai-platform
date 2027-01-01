import numpy as np


def main():

    weight = -5.0

    squared_average = 0.0

    learning_rate = 0.01

    beta = 0.9

    epsilon = 1e-8

    for _ in range(1000):

        gradient = 2 * (weight - 3)

        squared_average = (
            beta * squared_average
            + (1 - beta) * gradient ** 2
        )

        weight -= (
            learning_rate
            * gradient
            / (np.sqrt(squared_average) + epsilon)
        )

    print("Final weight:", weight)

    print("Final loss:", (weight - 3) ** 2)


if __name__ == "__main__":
    main()