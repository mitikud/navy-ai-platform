import numpy as np
import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "customer_id": [101, 102, 103],
        "age": [25, 40, 35],
        "income": [45000, 90000, 75000]
    })

    print("DataFrame:")
    print(df)

    print("\nShape:", df.shape)

    print("Dimensions:", df.ndim)

    print("Total elements:", df.size)

    print("Columns:", df.columns.tolist())

    print("Index:", df.index.tolist())

    print("\nTranspose:")
    print(df.T)

    print("\nSingle column:")
    print(df["income"])

    print("\nMultiple columns:")
    print(df[["age", "income"]])

    # Convert numeric features to a NumPy matrix
    features = df[
        ["age", "income"]
    ].to_numpy(dtype=np.float64)

    print("\nFeature matrix:")
    print(features)

    print("Matrix shape:", features.shape)

    spending = pd.DataFrame(
        [
            [100, 200, 300],
            [400, 500, 600],
            [700, 800, 900]
        ],
        columns=["Jan", "Feb", "Mar"],
        index=["C1", "C2", "C3"]
    )

    print("\nMonthly totals:")
    print(spending.sum(axis=0))

    print("\nCustomer totals:")
    print(spending.sum(axis=1))


if __name__ == "__main__":
    main()