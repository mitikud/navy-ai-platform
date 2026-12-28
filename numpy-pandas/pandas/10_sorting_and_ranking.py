import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "transaction_id": [1, 2, 3, 4, 5],
        "amount_cents": [
            25000,
            150000,
            7500,
            300000,
            90000
        ],
        "risk_score": [
            0.50,
            0.90,
            0.70,
            0.95,
            0.90
        ]
    })

    print("Ascending amounts:")
    print(
        df.sort_values("amount_cents")
    )

    print("\nDescending amounts:")
    print(
        df.sort_values(
            "amount_cents",
            ascending=False
        )
    )

    df["risk_rank"] = df["risk_score"].rank(
        method="dense",
        ascending=False
    ).astype("int64")

    print("\nRisk rankings:")
    print(
        df.sort_values("risk_rank")
    )

    print("\nTop three transactions:")
    print(
        df.nlargest(3, "amount_cents")
    )

    print("\nSmallest two transactions:")
    print(
        df.nsmallest(2, "amount_cents")
    )


if __name__ == "__main__":
    main()