import pandas as pd


def main() -> None:

    data = {
        "customer_id": [101, 102, 103, 104],
        "age": [25, 40, 35, 50],
        "income": [45000, 90000, 75000, 120000],
        "account_type": [
            "CHECKING",
            "SAVINGS",
            "CHECKING",
            "BOTH"
        ]
    }

    df = pd.DataFrame(data)

    print("Pandas version:", pd.__version__)

    print("\nCustomer DataFrame:")
    print(df)

    print("\nShape:", df.shape)

    print("\nColumns:", df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nAverage income:")
    print(df["income"].mean())

    print("\nCustomer statistics:")
    print(df.describe())


if __name__ == "__main__":
    main()