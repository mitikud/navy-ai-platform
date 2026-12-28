import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 101, 102, 101, 102, 103],
        "channel": [
            "MOBILE",
            "WEB",
            "ATM",
            "MOBILE",
            "WEB",
            "MOBILE"
        ],
        "amount_cents": [
            10000,
            20000,
            50000,
            30000,
            70000,
            90000
        ]
    })

    # Total spending per channel
    spending = pd.pivot_table(
        df,
        index="customer_id",
        columns="channel",
        values="amount_cents",
        aggfunc="sum",
        fill_value=0
    )

    print("Spending by channel:")
    print(spending)

    # Average spending per channel
    average = pd.pivot_table(
        df,
        index="customer_id",
        columns="channel",
        values="amount_cents",
        aggfunc="mean",
        fill_value=0
    )

    print("\nAverage spending:")
    print(average)

    # Frequency distribution
    frequency = pd.crosstab(
        df["customer_id"],
        df["channel"]
    )

    print("\nChannel frequency:")
    print(frequency)

    # Relative frequency
    proportions = pd.crosstab(
        df["customer_id"],
        df["channel"],
        normalize="index"
    )

    print("\nChannel proportions:")
    print(proportions.round(3))

    # Stable feature schema
    expected_channels = [
        "ATM",
        "BRANCH",
        "MOBILE",
        "WEB"
    ]

    features = spending.reindex(
        columns=expected_channels,
        fill_value=0
    )

    features = features.add_prefix(
        "spending_"
    )

    print("\nMachine learning features:")
    print(features)


if __name__ == "__main__":
    main()