import numpy as np


def main() -> None:

    values = np.array([
        1, 2, 3, 4, 5
    ], dtype=np.float64)

    print("Square:", np.square(values))
    print("Square root:", np.sqrt(values))
    print("Exponential:", np.exp(values))
    print("Natural logarithm:", np.log(values))

    print("Reduce:", np.add.reduce(values))

    print(
        "Accumulate:",
        np.add.accumulate(values)
    )

    print("Outer product:")

    print(np.multiply.outer(
        [1, 2, 3],
        [10, 20]
    ))

    transactions = np.array([
        500, -200, -100, 800, -300
    ])

    balances = (
        1000 + np.add.accumulate(transactions)
    )

    print("Running balances:", balances)

    inputs = np.array([
        -5, -2, 0, 2, 5
    ], dtype=np.float64)

    relu = np.maximum(0, inputs)

    sigmoid = np.exp(
        -np.logaddexp(0, -inputs)
    )

    tanh = np.tanh(inputs)

    print("ReLU:", relu)
    print("Sigmoid:", sigmoid)
    print("Tanh:", tanh)


if __name__ == "__main__":
    main()