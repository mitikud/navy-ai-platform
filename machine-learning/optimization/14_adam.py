import numpy as np


def main():

    weight = -5.0

    m = 0.0
    v = 0.0

    learning_rate = 0.05

    beta1 = 0.9
    beta2 = 0.999

    epsilon = 1e-8

    for t in range(1, 1001):

        gradient = 2 * (weight - 3)

        m = (
            beta1 * m
            + (1 - beta1) * gradient
        )

        v = (
            beta2 * v
            + (1 - beta2) * gradient ** 2
        )

        m_hat = m / (1 - beta1 ** t)

        v_hat = v / (1 - beta2 ** t)

        weight -= (
            learning_rate
            * m_hat
            / (np.sqrt(v_hat) + epsilon)
        )

    print("Final weight:", weight)

    print("Final loss:", (weight - 3) ** 2)


if __name__ == "__main__":
    main()