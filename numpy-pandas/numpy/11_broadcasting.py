import numpy as np


def main() -> None:

    amounts = np.array([100, 200, 300])

    # Scalar broadcasting
    print("Scalar broadcasting:")
    print(amounts + 10)

    matrix = np.array([
        [10, 20, 30],
        [40, 50, 60],
        [70, 80, 90]
    ])

    # Column-wise adjustment
    bias = np.array([1, 2, 3])

    print("Feature broadcasting:")
    print(matrix + bias)

    # Row-wise adjustment
    row_bias = np.array([
        [100],
        [200],
        [300]
    ])

    print("Row broadcasting:")
    print(matrix + row_bias)

    customers = np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780]
    ], dtype=np.float64)

    means = customers.mean(axis=0)
    stds = customers.std(axis=0)

    # Protect constant features
    safe_stds = np.where(stds == 0, 1, stds)

    normalized = (
        customers - means
    ) / safe_stds

    print("Means:", means)
    print("Standard deviations:", stds)

    print("Normalized:")
    print(normalized)

    print(
        "Normalized means:",
        normalized.mean(axis=0)
    )


if __name__ == "__main__":
    main()