from pathlib import Path

import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "raw"
        / "synthetic"
        / "transactions.csv"
    )

    df = pd.read_csv(
        source,
        parse_dates=["timestamp"]
    )

    print("Raw rows:", len(df))

    clean = df.drop_duplicates().copy()

    if clean["transaction_id"].duplicated().any():

        raise ValueError(
            "Conflicting transaction IDs"
        )

    print("Unique rows:", len(clean))

    high_value = clean[
        clean["amount_cents"] >= 100000
    ]

    print(
        "High-value transactions:",
        len(high_value)
    )

    print(
        "Fraud rate:",
        f"{clean['is_fraud'].mean():.2%}"
    )

    print(
        "Missing channels:",
        clean["channel"].isna().sum()
    )

    top = clean.nlargest(
        10,
        "amount_cents"
    )

    print("\nTop transactions:")
    print(top)

    clean["amount_dollars"] = (
        clean["amount_cents"] / 100
    )

    clean["transaction_hour"] = (
        clean["timestamp"].dt.hour
    )

    clean["is_weekend"] = (
        clean["timestamp"].dt.day_of_week >= 5
    ).astype("int8")

    investigation = clean[
        (clean["amount_cents"] >= 100000)
        & (clean["is_fraud"] == 1)
    ]

    output = (
        root / "data" / "processed" / "pandas"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    investigation.to_csv(
        output / "investigation.csv",
        index=False
    )

    print(
        "\nInvestigation records:",
        len(investigation)
    )


if __name__ == "__main__":
    main()