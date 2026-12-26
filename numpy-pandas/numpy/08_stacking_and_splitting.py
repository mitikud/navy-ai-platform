import numpy as np


def main() -> None:

    branch_a = np.array([
        [100, 200],
        [300, 400]
    ])

    branch_b = np.array([
        [500, 600],
        [700, 800]
    ])

    # Concatenate rows
    print("Concatenate rows:")
    print(np.concatenate(
        (branch_a, branch_b),
        axis=0
    ))

    # Concatenate columns
    print("Concatenate columns:")
    print(np.concatenate(
        (branch_a, branch_b),
        axis=1
    ))

    # Stack using a new dimension
    stacked = np.stack(
        (branch_a, branch_b),
        axis=0
    )

    print("Stacked shape:", stacked.shape)

    # Vertical stacking
    print("Vertical stack:")
    print(np.vstack((branch_a, branch_b)))

    # Horizontal stacking
    print("Horizontal stack:")
    print(np.hstack((branch_a, branch_b)))

    # Build a feature matrix
    ages = np.array([25, 35, 45])

    incomes = np.array([
        45000, 75000, 95000
    ])

    scores = np.array([650, 720, 780])

    features = np.column_stack(
        (ages, incomes, scores)
    )

    print("Feature matrix:")
    print(features)

    # Split into equal sections
    values = np.arange(12)

    print("Equal sections:")
    print(np.split(values, 3))

    # Split into unequal sections
    print("Unequal sections:")
    print(np.array_split(values, 5))

    # Split a matrix vertically
    print("Vertical split:")
    print(np.vsplit(branch_a, 2))

    # Split a matrix horizontally
    print("Horizontal split:")
    print(np.hsplit(branch_a, 2))


if __name__ == "__main__":
    main()