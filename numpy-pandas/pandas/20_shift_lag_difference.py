import numpy as np
import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 102, 101, 102, 101],

        "timestamp": pd.to_datetime([
            "2026-12-01 08:00",
            "2026-12-01 08:10",
            "2026-12-01 09:00",
            "2026-12-01 10:00",
            "2026-12-01 12:00"
        ], utc=True),

        "amount_cents": [
            10000,
            50000,
            20000,
            70000,
            15000
        ]
    })

    df = df.sort_values(
        ["customer_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("customer_id")

    # Previous transaction amount
    df["previous_amount_cents"] = (
        grouped["amount_cents"].shift(1)
    )

    # Two transactions ago
    df["lag_2_amount_cents"] = (
        grouped["amount_cents"].shift(2)
    )

    # Amount difference
    df["amount_difference_cents"] = (
        grouped["amount_cents"].diff()
    )

    # Relative amount change
    denominator = df[
        "previous_amount_cents"
    ].replace(0, np.nan)

    df["amount_change_ratio"] = (
        df["amount_difference_cents"]
        / denominator
    )

    # Time between transactions
    df["seconds_since_previous"] = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()