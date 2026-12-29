import pandas as pd


def main() -> None:

    df = pd.DataFrame({
        "amount": [150, 500, 200, 900],

        "channel": [
            "MOBILE", "WEB", "ATM", "BRANCH"
        ]
    })

    encoded = pd.get_dummies(
        df,
        columns=["channel"],
        dtype=int
    )

    print("Original dataset:")
    print(df)

    print("\nEncoded dataset:")
    print(encoded.to_string(index=False))

    print("\nDataset shape:")
    print(encoded.shape)


if __name__ == "__main__":
    main()