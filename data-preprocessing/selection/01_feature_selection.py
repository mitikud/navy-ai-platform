import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "transaction_id": [101, 102, 103, 104],
        "amount_cents": [10000, 50000, 20000, 900000],
        "count_1h": [1, 2, 1, 25],
        "new_device": [0, 0, 0, 1],
        "currency_code": [840, 840, 840, 840],
        "is_fraud": [0, 0, 0, 1]
    })

    features = [
        "amount_cents",
        "count_1h",
        "new_device"
    ]

    X = df[features].copy()

    y = df["is_fraud"].copy()

    print("Original dataset:")
    print(df)

    print("\nSelected features:")
    print(X)

    print("\nTarget:")
    print(y)

    print("\nFeature matrix shape:")
    print(X.shape)


if __name__ == "__main__":
    main()