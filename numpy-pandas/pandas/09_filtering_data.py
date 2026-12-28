from pathlib import Path

import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    df = pd.read_csv(
        root
        / "data"
        / "raw"
        / "synthetic"
        / "transactions.csv"
    )

    # Transactions worth at least $1,000
    high_value = df[
        df["amount_cents"] >= 100000
    ]

    print("High-value transactions:")
    print(high_value.head())

    # Multiple conditions
    mobile_high_value = df[
        (df["amount_cents"] >= 100000)
        & (df["channel"] == "MOBILE")
    ]

    print("\nMobile high-value transactions:")
    print(mobile_high_value.head())

    # IN operation
    digital = df[
        df["channel"].isin(["MOBILE", "WEB"])
    ]

    print("\nDigital transactions:", len(digital))

    # BETWEEN operation
    medium_value = df[
        df["amount_cents"].between(
            10000,
            50000
        )
    ]

    print(
        "Transactions between $100 and $500:",
        len(medium_value)
    )

    # Missing values
    missing_channel = df[
        df["channel"].isna()
    ]

    print(
        "Missing channels:",
        len(missing_channel)
    )

    # NOT operation
    normal_transactions = df[
        ~(df["is_fraud"] == 1)
    ]

    print(
        "Normal transaction rows:",
        len(normal_transactions)
    )

    # Query API
    result = df.query(
        "amount_cents >= 100000 and is_fraud == 1"
    )

    print("\nHigh-value simulated fraud:")
    print(result.head())


if __name__ == "__main__":
    main()