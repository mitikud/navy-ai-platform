import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "transaction_id": [1, 2, 3],
        "timestamp": [
            "2026-12-01 08:30:00",
            "2026-12-05 15:15:00",
            "2026-12-06 22:20:00"
        ],
        "amount_cents": [
            10000,
            20000,
            30000
        ]
    })

    # Convert strings to UTC timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )

    # Extract datetime features
    df["year"] = df["timestamp"].dt.year

    df["month"] = df["timestamp"].dt.month

    df["day"] = df["timestamp"].dt.day

    df["hour"] = df["timestamp"].dt.hour

    df["day_of_week"] = (
        df["timestamp"].dt.day_of_week
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype("int8")

    df["quarter"] = df["timestamp"].dt.quarter

    # Convert to Eastern time
    df["local_timestamp"] = (
        df["timestamp"]
        .dt.tz_convert("America/New_York")
    )

    # Sort chronologically
    df = df.sort_values("timestamp")

    print(df.to_string(index=False))

    # Date range filtering
    filtered = df[
        df["timestamp"] >= pd.Timestamp(
            "2026-12-05",
            tz="UTC"
        )
    ]

    print("\nFiltered transactions:")
    print(filtered)


if __name__ == "__main__":
    main()