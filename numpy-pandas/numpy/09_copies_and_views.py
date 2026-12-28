import numpy as np


def main() -> None:

    original = np.array([
        100, 200, 300, 400, 500
    ])

    # Create a view
    view = original[1:4]

    print("Original:", original)
    print("View:", view)

    print(
        "View shares memory:",
        np.shares_memory(original, view)
    )

    view[0] = 999

    print("Modified original:", original)

    # Create an independent copy
    copied = original[1:4].copy()

    copied[0] = 777

    print("Copied:", copied)
    print("Original:", original)

    print(
        "Copy shares memory:",
        np.shares_memory(original, copied)
    )

    # Advanced indexing
    selected = original[[0, 2, 4]]

    print(
        "Fancy indexing shares memory:",
        np.shares_memory(original, selected)
    )

    # Boolean indexing
    filtered = original[original > 200]

    print(
        "Boolean indexing shares memory:",
        np.shares_memory(original, filtered)
    )

    matrix = np.arange(12).reshape(3, 4)

    flattened = matrix.flatten()
    raveled = matrix.ravel()
    transposed = matrix.T

    print(
        "Flatten shares memory:",
        np.shares_memory(matrix, flattened)
    )

    print(
        "Ravel shares memory:",
        np.shares_memory(matrix, raveled)
    )

    print(
        "Transpose shares memory:",
        np.shares_memory(matrix, transposed)
    )


if __name__ == "__main__":
    main()