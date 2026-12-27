import numpy as np
import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "transaction_id": [1, 2, 3, 4],
        "amount_cents": [
            5000,
            25000,
            150000,
            300000
        ]
    })

    df["amount_dollars"] = (
        df["amount_cents"] / 100
    )

    df["is_high_value"] = (
        df["amount_cents"] >= 100000
    ).astype("int8")

    df["amount_category"] = np.select(
        [
            df["amount_cents"] < 10000,
            df["amount_cents"] < 100000
        ],
        [
            "LOW",
            "MEDIUM"
        ],
        default="HIGH"
    )

    df["review_required"] = False

    df.loc[
        df["is_high_value"] == 1,
        "review_required"
    ] = True

    print("Engineered features:")
    print(df)

    renamed = df.rename(
        columns={
            "amount_dollars": "amount_usd"
        }
    )

    print("\nRenamed columns:")
    print(renamed)

    reduced = renamed.drop(
        columns=["review_required"]
    )

    print("\nReduced DataFrame:")
    print(reduced)


if __name__ == "__main__":
    main()