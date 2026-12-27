import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "transaction_id": [1, 2, 3, 4, 5, 6],
        "customer_id": [101, 101, 102, 101, 102, 103],
        "amount_cents": [
            10000,
            20000,
            50000,
            30000,
            70000,
            90000
        ],
        "channel": [
            "MOBILE",
            "WEB",
            "ATM",
            "MOBILE",
            "WEB",
            "MOBILE"
        ]
    })

    print("Original transactions:")
    print(df)

    # Single aggregation
    print("\nTotal spending by customer:")

    print(
        df.groupby("customer_id")[
            "amount_cents"
        ].sum()
    )

    # Multiple named aggregations
    summary = df.groupby(
        "customer_id",
        as_index=False
    ).agg(
        transaction_count=("transaction_id", "size"),
        total_amount_cents=("amount_cents", "sum"),
        average_amount_cents=("amount_cents", "mean"),
        minimum_amount_cents=("amount_cents", "min"),
        maximum_amount_cents=("amount_cents", "max"),
        unique_channels=("channel", "nunique")
    )

    print("\nCustomer summary:")
    print(summary.to_string(index=False))

    # Group by multiple columns
    channel_summary = df.groupby(
        ["customer_id", "channel"],
        as_index=False
    ).agg(
        transaction_count=("transaction_id", "size"),
        total_amount_cents=("amount_cents", "sum")
    )

    print("\nCustomer channel summary:")
    print(channel_summary)

    # Filter entire groups
    active_customers = df.groupby(
        "customer_id"
    ).filter(
        lambda group: len(group) >= 2
    )

    print("\nCustomers with multiple transactions:")
    print(active_customers)


if __name__ == "__main__":
    main()