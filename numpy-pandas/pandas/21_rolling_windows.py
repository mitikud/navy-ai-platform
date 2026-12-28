import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "amount_cents": [
            10000,
            20000,
            30000,
            40000,
            50000,
            60000
        ]
    })

    # Includes current observation
    df["rolling_mean_3"] = (
        df["amount_cents"]
        .rolling(3, min_periods=1)
        .mean()
    )

    # Excludes current observation
    history = df["amount_cents"].shift(1)

    df["historical_mean_3"] = (
        history
        .rolling(3, min_periods=1)
        .mean()
    )

    df["historical_sum_3"] = (
        history
        .rolling(3, min_periods=1)
        .sum()
    )

    df["historical_max_3"] = (
        history
        .rolling(3, min_periods=1)
        .max()
    )

    df["historical_std_3"] = (
        history
        .rolling(3, min_periods=2)
        .std()
    )

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()