import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "amount_cents": [
            10000,
            20000,
            30000,
            40000,
            50000
        ]
    })

    history = df["amount_cents"].shift(1)

    df["historical_count"] = (
        history.expanding().count()
    )

    df["historical_total_cents"] = (
        history.expanding().sum()
    )

    df["historical_mean_cents"] = (
        history.expanding().mean()
    )

    df["historical_max_cents"] = (
        history.expanding().max()
    )

    df["historical_std_cents"] = (
        history.expanding(min_periods=2).std()
    )

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()