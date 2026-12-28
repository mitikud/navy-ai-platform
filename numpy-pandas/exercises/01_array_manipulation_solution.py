import numpy as np


def main() -> None:

    # Columns: Age, Income, Credit Score, Balance
    dataset = np.array([
        [25, 45000, 650, 1000],
        [35, 75000, 720, 5000],
        [45, 95000, 780, 9000],
        [55, 120000, 800, 15000],
        [30, 60000, 690, 3000]
    ])

    print("Original dataset:")
    print(dataset)

    # Exercise 1: Filter by income
    print("\n1. Income >= 70000")

    high_income = dataset[
        dataset[:, 1] >= 70000
    ]

    print(high_income)

    # Exercise 2: Multiple conditions
    print("\n2. Credit score >= 700 and balance >= 5000")

    mask = (
        (dataset[:, 2] >= 700) &
        (dataset[:, 3] >= 5000)
    )

    qualified_customers = dataset[mask]

    print(qualified_customers)

    # Exercise 3: Feature selection
    print("\n3. Income and credit score")

    features = dataset[:, [1, 2]]

    print(features)

    # Exercise 4: Create batches
    print("\n4. Customer batches")

    batch_size = 2

    batches = [
        dataset[i:i + batch_size].copy()
        for i in range(
            0, len(dataset), batch_size
        )
    ]

    for index, batch in enumerate(batches, start=1):

        print(f"Batch {index}:")
        print(batch)

    # Exercise 5: Memory isolation
    print("\n5. Modify batch independently")

    batches[0][0, 0] = 999

    print("Modified batch:")
    print(batches[0])

    print("Original dataset:")
    print(dataset)

    print(
        "Shared memory:",
        np.shares_memory(dataset, batches[0])
    )

    # Exercise 6: Transpose
    print("\n6. Transposed dataset")

    transposed = dataset.T

    print(transposed)

    print("Original shape:", dataset.shape)
    print("Transposed shape:", transposed.shape)


if __name__ == "__main__":
    main()