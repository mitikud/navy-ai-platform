import numpy as np


def main() -> None:

    amounts = np.array([
        100, 200, 300, 400, 500
    ], dtype=np.float64)

    # Calculate transaction fees
    fees = amounts * 0.02

    # Calculate total amounts including fees
    totals = amounts + fees

    # Apply a 10% discount
    discounted = amounts * 0.90

    # Calculate squared amounts
    squared = amounts ** 2

    # Calculate square roots
    roots = np.sqrt(amounts)

    # Conditional vectorized operation
    risk_flags = np.where(
        amounts >= 300,
        1,
        0
    )

    print("Amounts:", amounts)
    print("Fees:", fees)
    print("Totals:", totals)
    print("Discounted:", discounted)
    print("Squared:", squared)
    print("Square roots:", roots)
    print("Risk flags:", risk_flags)


if __name__ == "__main__":
    main()