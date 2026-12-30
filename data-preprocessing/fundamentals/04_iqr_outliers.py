import pandas as pd


def main() -> None:

    amounts = pd.Series([
        100, 120, 130, 140, 150,
        160, 180, 200, 5000
    ])

    q1 = amounts.quantile(0.25)

    q3 = amounts.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr

    upper = q3 + 1.5 * iqr

    df = pd.DataFrame({
        "amount": amounts
    })

    df["is_outlier"] = (
        (amounts < lower)
        | (amounts > upper)
    )

    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower boundary:", lower)
    print("Upper boundary:", upper)

    print(df)

    assert df["is_outlier"].sum() == 1


if __name__ == "__main__":
    main()