import numpy as np


def main() -> None:

    amounts = np.array([
        100, 200, 300, 400, 500
    ])

    print("First:", amounts[0])
    print("Last:", amounts[-1])

    print("First three:", amounts[:3])
    print("From index two:", amounts[2:])
    print("Middle:", amounts[1:4])
    print("Every second:", amounts[::2])
    print("Reverse:", amounts[::-1])

    customers = np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780],
        [55, 120000, 800]
    ])

    # Select an individual value
    print("Credit score:", customers[1, 2])

    # Select the entire first customer
    print("First customer:", customers[0, :])

    # Select income for every customer
    print("Income:", customers[:, 1])

    # Select the first two customers
    print("First two customers:")
    print(customers[:2, :])

    # Select income and credit score
    print("Selected features:")
    print(customers[:, 1:3])


if __name__ == "__main__":
    main()