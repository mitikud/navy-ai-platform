from pathlib import Path

import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    df = pd.read_csv(
        root
        / "data"
        / "raw"
        / "synthetic"
        / "transactions.csv",
        parse_dates=["timestamp"]
    )

    print("\n--- FIRST FIVE ROWS ---")
    print(df.head())

    print("\n--- LAST FIVE ROWS ---")
    print(df.tail())

    print("\n--- RANDOM SAMPLE ---")
    print(
        df.sample(
            n=5,
            random_state=42
        )
    )

    print("\n--- DATAFRAME INFORMATION ---")
    df.info(memory_usage="deep")

    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(df.describe())

    print("\n--- MISSING VALUES ---")
    print(df.isna().sum())

    print("\n--- DUPLICATE ROWS ---")
    print(df.duplicated().sum())

    print("\n--- UNIQUE VALUES ---")
    print(df.nunique())

    print("\n--- CHANNEL DISTRIBUTION ---")
    print(
        df["channel"].value_counts(
            dropna=False
        )
    )

    print("\n--- FRAUD DISTRIBUTION ---")
    print(
        df["is_fraud"].value_counts(
            normalize=True
        )
    )

    print("\n--- TRANSACTION PERCENTILES ---")
    print(
        df["amount_cents"].quantile(
            [0.25, 0.50, 0.75, 0.95, 0.99]
        ) / 100
    )

    print("\n--- MEMORY USAGE ---")
    print(
        df.memory_usage(deep=True)
    )


if __name__ == "__main__":
    main()