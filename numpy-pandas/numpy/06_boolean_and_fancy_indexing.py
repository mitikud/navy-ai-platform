import numpy as np


def main() -> None:

    amounts = np.array([
        100, 1500, 250,
        3000, 750, 5000
    ])

    # Boolean masking
    mask = amounts >= 1000

    print("Mask:", mask)
    print("High amounts:", amounts[mask])

    # Multiple conditions
    selected = amounts[
        (amounts >= 1000) &
        (amounts <= 4000)
    ]

    print("Selected amounts:", selected)

    # Logical OR
    unusual = amounts[
        (amounts < 200) |
        (amounts > 4000)
    ]

    print("Unusual amounts:", unusual)

    # Count matching values
    print("Matching count:", np.count_nonzero(mask))

    # Return matching indices
    print("Matching indices:", np.where(mask)[0])

    # Fancy indexing
    print("Selected positions:", amounts[[0, 2, 4]])

    # Conditional transformation
    categories = np.where(
        amounts >= 1000,
        "REVIEW",
        "NORMAL"
    )

    print("Categories:", categories)

    customers = np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780],
        [55, 120000, 800]
    ])

    # Filter rows based on credit score
    selected_customers = customers[
        customers[:, 2] >= 750
    ]

    print("Selected customers:")
    print(selected_customers)


if __name__ == "__main__":
    main()