import pandas as pd


def main() -> None:

    transactions = pd.DataFrame({
        "transaction_id": [101, 102, 103, 104, 105],
        "amount": [100, 500, 250, 3000, 1500],
        "new_device": [0, 0, 1, 1, 0],
        "count_1h": [1, 2, 25, 15, 1],
        "is_fraud": [0, 0, 1, 1, 0]
    })

    transactions = transactions.set_index(
        "transaction_id"
    )

    feature_columns = [
        "amount",
        "new_device",
        "count_1h"
    ]

    X = transactions[feature_columns].copy()

    y = transactions["is_fraud"].copy()

    print("Feature matrix:")
    print(X)

    print("\nTarget vector:")
    print(y)

    print("\nFeature shape:", X.shape)

    print("Target shape:", y.shape)

    assert X.index.equals(y.index)

    assert "is_fraud" not in X.columns


if __name__ == "__main__":
    main()