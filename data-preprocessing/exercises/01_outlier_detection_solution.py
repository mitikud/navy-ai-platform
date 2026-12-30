from pathlib import Path

import pandas as pd

from navy_ai.outlier_handler import OutlierHandler


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "processed"
        / "pandas"
        / "temporal_transaction_features.csv"
    )

    df = pd.read_csv(
        source,
        parse_dates=["timestamp"]
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # Chronological 70% training boundary
    split_index = int(len(df) * 0.70)

    cutoff = df.iloc[split_index]["timestamp"]

    # Keep identical timestamps together
    train = df[df["timestamp"] < cutoff].copy()

    test = df[df["timestamp"] >= cutoff].copy()

    handler = OutlierHandler([
        "amount_cents",
        "count_1h",
        "count_24h",
        "historical_amount_ratio"
    ])

    handler.fit(train)

    flagged = handler.flag(test)

    print("Training rows:", len(train))

    print("Testing rows:", len(test))

    print("\nOutlier report:")

    print(handler.report(test))

    print("\nFlagged transactions:")

    print(flagged["has_outlier"].sum())

    # Verify original amounts are preserved
    pd.testing.assert_series_equal(
        flagged["amount_cents"],
        test["amount_cents"]
    )

    destination = (
        root
        / "data"
        / "processed"
        / "outliers"
        / "flagged_transactions.csv"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    flagged.to_csv(
        destination,
        index=False
    )

    print("Exported:", destination)


if __name__ == "__main__":
    main()