import numpy as np


def main() -> None:

    # Create from an existing list
    transactions = np.array(
        [100, 200, 300, 400, 500]
    )

    # Initialize five zero values
    zeros = np.zeros(5)

    # Initialize five values with one
    ones = np.ones(5)

    # Initialize all values with 100
    default_balance = np.full(5, 100)

    # Allocate uninitialized memory
    empty_array = np.empty(5)

    # Generate values with a step of 10
    sequence = np.arange(0, 100, 10)

    # Generate five evenly spaced values
    thresholds = np.linspace(0, 1, 5)

    # Create an identity matrix
    identity = np.eye(3)

    # Create a diagonal matrix
    diagonal = np.diag([10, 20, 30])

    # Create a two-dimensional array
    transaction_matrix = np.zeros((3, 4))

    print("Transactions:", transactions)
    print("Zeros:", zeros)
    print("Ones:", ones)
    print("Default balance:", default_balance)

    # Initialize before reading the values
    empty_array.fill(0)
    print("Initialized empty array:", empty_array)

    print("Sequence:", sequence)
    print("Thresholds:", thresholds)

    print("Identity matrix:\n", identity)
    print("Diagonal matrix:\n", diagonal)

    print(
        "Transaction matrix:\n",
        transaction_matrix
    )


if __name__ == "__main__":
    main()