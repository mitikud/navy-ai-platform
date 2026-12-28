import numpy as np

from navy_ai.array_manipulation import (
    combine_datasets,
    create_batches,
    create_feature_matrix,
    filter_rows,
    filter_transactions,
    flatten_dataset,
    reshape_dataset,
    select_features
)


def main() -> None:

    amounts = np.array([
        100, 1500, 250,
        3000, 750, 5000
    ])

    print("\n--- Transaction filtering ---")

    selected = filter_transactions(
        amounts,
        minimum=1000,
        maximum=4000
    )

    print(selected)

    print("\n--- Customer datasets ---")

    branch_a = np.array([
        [25, 45000, 650],
        [35, 75000, 720]
    ])

    branch_b = np.array([
        [45, 95000, 780],
        [55, 120000, 800]
    ])

    combined = combine_datasets([
        branch_a,
        branch_b
    ])

    print("Combined dataset:")
    print(combined)

    print("\n--- Feature selection ---")

    features = select_features(
        combined,
        [1, 2]
    )

    print(features)

    print("\n--- Customer filtering ---")

    customers = filter_rows(
        combined,
        feature_index=2,
        minimum=750
    )

    print(customers)

    print("\n--- Batch processing ---")

    batches = create_batches(
        combined,
        batch_size=2
    )

    for index, batch in enumerate(
        batches,
        start=1
    ):
        print(f"Batch {index}:")
        print(batch)

    print("\n--- Feature matrix creation ---")

    matrix = create_feature_matrix([
        [25, 35, 45],
        [45000, 75000, 95000],
        [650, 720, 780]
    ])

    print(matrix)

    print("\n--- Reshaping ---")

    reshaped = reshape_dataset(
        combined,
        (2, 2, 3)
    )

    print("Shape:", reshaped.shape)

    print("\n--- Flattening ---")

    print(flatten_dataset(combined))

    print("\n--- Memory protection ---")

    batches[0][0, 0] = 999

    print("Modified batch:")
    print(batches[0])

    print("Original dataset:")
    print(combined)


if __name__ == "__main__":
    main()