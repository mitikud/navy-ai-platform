import pandas as pd


def main() -> None:

    # Synthetic banking dataset
    df = pd.DataFrame({
        "customer_id": [
            "C001", "C002", "C003", "C004", "C005"
        ],
        "age": [
            25, None, 45, 55, 30
        ],
        "income": [
            45000, 75000, None, 120000, 60000
        ],
        "channel": [
            "MOBILE", "WEB", "ATM", "MOBILE", "WEB"
        ],
        "amount": [
            150, 300, 5000, 250, 800
        ],
        "is_fraud": [
            0, 0, 1, 0, 0
        ]
    })

    print("Original dataset:")
    print(df)

    # Inspect the dataset
    print("\nDataset shape:")
    print(df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    # Explicitly select model input features
    feature_columns = [
        "age",
        "income",
        "channel",
        "amount"
    ]

    X = df[feature_columns].copy()

    # Separate the target variable
    y = df["is_fraud"].copy()

    # Identify numerical features
    numerical_features = (
        X.select_dtypes(include="number")
        .columns
        .tolist()
    )

    # Identify categorical features
    categorical_features = (
        X.select_dtypes(
            include=["object", "string", "category"]
        )
        .columns
        .tolist()
    )

    print("\nInput features:")
    print(X)

    print("\nTarget variable:")
    print(y)

    print("\nNumerical features:")
    print(numerical_features)

    print("\nCategorical features:")
    print(categorical_features)

    print("\nClass distribution:")
    print(y.value_counts())

    print("\nClass percentages:")
    print(y.value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()