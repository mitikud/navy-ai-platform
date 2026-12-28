import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 102, 103],
        "income": ["45000", "90000", "INVALID"],
        "credit_score": [700, None, 750],
        "account_type": [
            "CHECKING",
            "SAVINGS",
            "CHECKING"
        ],
        "created_at": [
            "2026-01-01",
            "2026-02-01",
            "INVALID"
        ]
    })

    print("Original data types:")
    print(df.dtypes)

    df["income"] = pd.to_numeric(
        df["income"],
        errors="coerce"
    )

    df["credit_score"] = (
        df["credit_score"].astype("Int64")
    )

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df["account_type"] = (
        df["account_type"].astype("category")
    )

    print("\nConverted DataFrame:")
    print(df)

    print("\nConverted data types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    # Memory comparison
    channels = pd.Series(
        ["MOBILE", "WEB", "ATM", "BRANCH"] * 25000,
        dtype="object"
    )

    categorical = channels.astype("category")

    print(
        "\nOriginal memory:",
        channels.memory_usage(deep=True)
    )

    print(
        "Categorical memory:",
        categorical.memory_usage(deep=True)
    )


if __name__ == "__main__":
    main()