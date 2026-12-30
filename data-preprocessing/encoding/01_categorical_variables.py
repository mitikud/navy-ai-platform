import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "amount": [150, 500, 200, 900],

        "channel": [
            "MOBILE", "WEB", "ATM", "BRANCH"
        ],

        "account_type": [
            "CHECKING", "SAVINGS", "CHECKING", "BOTH"
        ],

        "risk_level": [
            "LOW", "MEDIUM", "LOW", "HIGH"
        ]
    })

    print("Original dataset:")
    print(df)

    categorical_columns = (
        df.select_dtypes(
            include=["object", "string", "category"]
        )
        .columns
        .tolist()
    )

    print("\nCategorical columns:")
    print(categorical_columns)

    for column in categorical_columns:

        print(f"\nColumn: {column}")

        print("Unique values:")
        print(df[column].unique())

        print("Cardinality:")
        print(df[column].nunique())

        print("Category distribution:")
        print(df[column].value_counts())


if __name__ == "__main__":
    main()