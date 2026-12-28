import pandas as pd

from navy_ai.temporal_features import (
    TemporalFeatureEngine
)


def main() -> None:

    transactions = pd.DataFrame({

        "transaction_id": [1, 2, 3, 4, 5],

        "customer_id": [101] * 5,

        "timestamp": pd.to_datetime([
            "2026-12-01 09:00",
            "2026-12-01 09:03",
            "2026-12-01 09:10",
            "2026-12-01 10:00",
            "2026-12-01 10:02"
        ], utc=True),

        "amount_cents": [
            10000,
            20000,
            30000,
            50000,
            200000
        ],

        "channel": [
            "MOBILE",
            "WEB",
            "MOBILE",
            "ATM",
            "WEB"
        ]
    })

    features = TemporalFeatureEngine.build_features(
        transactions
    )

    columns = [
        "transaction_id",
        "amount_cents",
        "previous_amount_cents",
        "historical_mean_cents",
        "count_1h",
        "historical_amount_ratio",
        "historical_zscore"
    ]

    print(
        features[columns]
        .round(2)
        .to_string(index=False)
    )

    # Example analytical review rule
    review = features[
        features["historical_zscore"].abs() >= 3
    ]

    print("\nTransactions requiring analytical review:")

    print(
        review[columns]
        .round(2)
        .to_string(index=False)
    )

    # Verify historical average for last transaction
    last = features.iloc[-1]

    assert last["historical_mean_cents"] == 27500

    assert last["count_1h"] == 3

    print("\nAssignment validation passed")


if __name__ == "__main__":
    main()