import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "amount_cents": [
            10000,
            12000,
            11000,
            13000,
            60000,
            55000,
            58000
        ]
    })

    history = df["amount_cents"].shift(1)

    df["historical_ewma_slow"] = (
        history
        .ewm(alpha=0.1, adjust=False)
        .mean()
    )

    df["historical_ewma_medium"] = (
        history
        .ewm(alpha=0.3, adjust=False)
        .mean()
    )

    df["historical_ewma_fast"] = (
        history
        .ewm(alpha=0.8, adjust=False)
        .mean()
    )

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()