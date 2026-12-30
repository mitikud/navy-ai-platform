import pandas as pd

from sklearn.preprocessing import (
    RobustScaler,
    StandardScaler
)


def main() -> None:

    df = pd.DataFrame({
        "amount": [
            100, 120, 130, 140, 150,
            160, 180, 200, 5000
        ]
    })

    standard = StandardScaler()

    robust = RobustScaler(
        quantile_range=(25, 75)
    )

    result = df.copy()

    result["standard"] = (
        standard.fit_transform(df).ravel()
    )

    result["robust"] = (
        robust.fit_transform(df).ravel()
    )

    print(result.round(4))

    print("\nRobust center:")
    print(robust.center_)

    print("\nRobust scale:")
    print(robust.scale_)


if __name__ == "__main__":
    main()