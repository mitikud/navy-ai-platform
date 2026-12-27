import numpy as np


def main() -> None:

    rng = np.random.default_rng(42)

    customers = np.array([
        101, 102, 103, 104, 105
    ])

    print("With replacement:")

    print(rng.choice(
        customers,
        size=10,
        replace=True
    ))

    print("Without replacement:")

    print(rng.choice(
        customers,
        size=3,
        replace=False
    ))

    transaction_types = [
        "PURCHASE",
        "TRANSFER",
        "ATM",
        "DEPOSIT"
    ]

    selected = rng.choice(
        transaction_types,
        size=10000,
        p=[0.60, 0.20, 0.15, 0.05]
    )

    categories, counts = np.unique(
        selected,
        return_counts=True
    )

    print("Category distribution:")

    for category, count in zip(
        categories,
        counts
    ):

        print(category, count)

    # Shuffle a copy
    shuffled = rng.permutation(customers)

    print("Original:", customers)

    print("Shuffled:", shuffled)

    # Create train/validation/test splits
    indices = rng.permutation(10000)

    train = indices[:7000]

    validation = indices[7000:8500]

    test = indices[8500:]

    print("Training:", train.size)

    print("Validation:", validation.size)

    print("Testing:", test.size)

    # Verify no overlapping indices
    assert np.intersect1d(
        train,
        test
    ).size == 0

    assert np.intersect1d(
        train,
        validation
    ).size == 0

    assert np.intersect1d(
        validation,
        test
    ).size == 0


if __name__ == "__main__":
    main()