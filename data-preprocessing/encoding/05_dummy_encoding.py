import pandas as pd

from sklearn.preprocessing import OneHotEncoder


def main() -> None:

    df = pd.DataFrame({
        "channel": [
            "ATM", "MOBILE", "WEB", "ATM"
        ]
    })

    pandas_encoded = pd.get_dummies(
        df,
        columns=["channel"],
        drop_first=True,
        dtype=int
    )

    print("Pandas dummy encoding:")
    print(pandas_encoded)

    encoder = OneHotEncoder(
        drop="first",
        sparse_output=False,
        dtype=int
    )

    result = encoder.fit_transform(df)

    print("\nScikit-learn dummy encoding:")

    print(pd.DataFrame(
        result,
        columns=encoder.get_feature_names_out()
    ))


if __name__ == "__main__":
    main()