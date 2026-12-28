import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 102, 103],
        "income": [45000, 90000, 75000]
    })

    print("Original:")
    print(df)

    indexed = df.set_index(
        "customer_id",
        verify_integrity=True
    )

    print("\nIndexed DataFrame:")
    print(indexed)

    print("\nCustomer 102:")
    print(indexed.loc[102])

    print("\nFirst row:")
    print(indexed.iloc[0])

    print("\nUnique index:")
    print(indexed.index.is_unique)

    print("\nReset index:")
    print(indexed.reset_index())

    # Date-based index
    transactions = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-02-01"
        ]),
        "amount": [100, 200, 300]
    })

    transactions = transactions.set_index(
        "timestamp"
    ).sort_index()

    print("\nJanuary transactions:")
    print(transactions.loc["2026-01"])


if __name__ == "__main__":
    main()