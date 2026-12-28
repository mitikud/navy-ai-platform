import numpy as np
import pandas as pd


def categorize_amount(amount_cents: int) -> str:

    if amount_cents < 10000:
        return "LOW"

    if amount_cents < 100000:
        return "MEDIUM"

    return "HIGH"


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 101, 101, 102, 102],
        "amount_cents": [
            10000,
            20000,
            30000,
            50000,
            70000
        ],
        "channel": [
            "MOBILE",
            "WEB",
            "MOBILE",
            "ATM",
            "WEB"
        ],
        "new_device": [0, 0, 1, 0, 1]
    })

    # Element-level mapping
    channel_mapping = {
        "MOBILE": 1,
        "WEB": 2,
        "ATM": 3,
        "BRANCH": 4
    }

    df["channel_code"] = (
        df["channel"].map(channel_mapping)
    )

    # Apply custom function
    df["amount_category"] = (
        df["amount_cents"].apply(
            categorize_amount
        )
    )

    # Equivalent vectorized transformation
    df["vectorized_category"] = np.select(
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

    # Group-level transformation
    df["customer_average_cents"] = (
        df.groupby("customer_id")[
            "amount_cents"
        ].transform("mean")
    )

    # Calculate deviation
    df["amount_deviation_cents"] = (
        df["amount_cents"]
        - df["customer_average_cents"]
    )

    # Avoid division by zero
    denominator = df[
        "customer_average_cents"
    ].replace(0, np.nan)

    df["amount_ratio"] = (
        df["amount_cents"] / denominator
    )

    # Vectorized business condition
    df["review_required"] = (
        (df["amount_cents"] >= 100000)
        & (df["new_device"] == 1)
    )

    print("Transformed transactions:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()