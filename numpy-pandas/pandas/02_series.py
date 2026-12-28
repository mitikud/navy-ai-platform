import pandas as pd


def main() -> None:

    income = pd.Series(
        [45000, 90000, 75000, 120000],
        index=[101, 102, 103, 104],
        name="annual_income"
    )

    print("Income Series:")
    print(income)

    print("\nIndex:", income.index)

    print("Values:", income.to_numpy())

    print("Data type:", income.dtype)

    print("Size:", income.size)

    print("Dimensions:", income.ndim)

    # Label-based selection
    print("\nCustomer 102:", income.loc[102])

    # Position-based selection
    print("Second customer:", income.iloc[1])

    # Vectorized calculation
    updated_income = income * 1.10

    print("\nIncome after 10% increase:")
    print(updated_income)

    # Boolean filtering
    high_income = income[income >= 80000]

    print("\nHigh-income customers:")
    print(high_income)

    # Statistical operations
    print("\nMean:", income.mean())
    print("Median:", income.median())
    print("Maximum:", income.max())
    print("Minimum:", income.min())

    # Index alignment
    balances = pd.Series({
        101: 1000,
        102: 2000,
        103: 3000
    })

    deposits = pd.Series({
        103: 500,
        101: 100,
        102: 200
    })

    print("\nAligned addition:")
    print(balances + deposits)


if __name__ == "__main__":
    main()