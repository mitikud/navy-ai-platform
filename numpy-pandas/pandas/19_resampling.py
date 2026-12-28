import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-12-01 08:00",
            "2026-12-01 08:30",
            "2026-12-01 10:00",
            "2026-12-02 09:00",
            "2026-12-02 15:00",
            "2026-12-03 11:00"
        ], utc=True),

        "amount_cents": [
            10000,
            20000,
            15000,
            30000,
            20000,
            40000
        ]
    })

    df = df.set_index("timestamp")

    # Hourly transaction totals
    hourly = df.resample("h").agg(
        total_amount_cents=("amount_cents", "sum"),
        transaction_count=("amount_cents", "size")
    )

    print("Hourly summary:")
    print(hourly.head(10))

    # Daily summary
    daily = df.resample("D").agg(
        total_amount_cents=("amount_cents", "sum"),
        average_amount_cents=("amount_cents", "mean"),
        transaction_count=("amount_cents", "size")
    )

    print("\nDaily summary:")
    print(daily)

    # Monthly summary
    monthly = df.resample("MS").agg(
        total_amount_cents=("amount_cents", "sum"),
        transaction_count=("amount_cents", "size")
    )

    print("\nMonthly summary:")
    print(monthly)


if __name__ == "__main__":
    main()