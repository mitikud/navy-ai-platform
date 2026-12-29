import numpy as np
import pandas as pd


def main() -> None:

    amounts = np.array([
        100, 120, 150, 130, 110,
        140, 160, 125, 135, 145,
        115, 5000
    ], dtype=np.float64)

    mean = np.mean(amounts)

    std = np.std(amounts)

    if std == 0:
        zscores = np.zeros_like(amounts)
    else:
        zscores = (amounts - mean) / std

    df = pd.DataFrame({
        "amount": amounts,
        "zscore": zscores,
        "is_outlier": np.abs(zscores) > 3
    })

    print("Mean:", mean)

    print("Standard deviation:", std)

    print(df.round(2))

    print("\nDetected outliers:")

    print(df[df["is_outlier"]])


if __name__ == "__main__":
    main()