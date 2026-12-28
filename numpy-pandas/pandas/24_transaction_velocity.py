import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-12-01 09:00",
            "2026-12-01 09:10",
            "2026-12-01 09:20",
            "2026-12-01 09:55",
            "2026-12-01 10:00"
        ], utc=True),

        "amount_cents": [
            10000,
            20000,
            30000,
            40000,
            50000
        ]
    })

    df = df.sort_values("timestamp")

    for window in ["5min", "30min", "1h", "24h"]:

        rolling = df.rolling(
            window,
            on="timestamp",
            closed="left",
            min_periods=0
        )["amount_cents"]

        df[f"count_{window}"] = (
            rolling.count().astype("int64")
        )

        df[f"spending_{window}_cents"] = (
            rolling.sum()
        )

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()