import pandas as pd


def main() -> None:

    df = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104],
            "age": [25, 40, 35, 50],
            "income": [45000, 90000, 75000, 120000]
        },
        index=[10, 20, 30, 40]
    )

    print("Single column:")
    print(df["income"])

    print("\nMultiple columns:")
    print(df[["age", "income"]])

    print("\nLabel selection:")
    print(df.loc[20])

    print("\nPosition selection:")
    print(df.iloc[2])

    print("\nLabel slicing:")
    print(df.loc[10:30])

    print("\nPosition slicing:")
    print(df.iloc[0:3])

    print("\nSelected rows and columns:")
    print(
        df.loc[
            [10, 30],
            ["customer_id", "income"]
        ]
    )

    # Access one value by label
    print("\nScalar by label:")
    print(df.at[20, "income"])

    # Access one value by position
    print("\nScalar by position:")
    print(df.iat[1, 2])


if __name__ == "__main__":
    main()