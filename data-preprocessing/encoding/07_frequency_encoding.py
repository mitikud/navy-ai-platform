import pandas as pd


def main() -> None:

    train = pd.DataFrame({
        "channel": (
            ["MOBILE"] * 600
            + ["WEB"] * 250
            + ["ATM"] * 100
            + ["BRANCH"] * 50
        )
    })

    test = pd.DataFrame({
        "channel": [
            "MOBILE",
            "ATM",
            "BRANCH",
            "VOICE"
        ]
    })

    # Learn category frequencies
    frequency_map = (
        train["channel"]
        .value_counts(normalize=True)
        .to_dict()
    )

    # Apply learned frequencies
    test["channel_frequency"] = (
        test["channel"]
        .map(frequency_map)
        .fillna(0.0)
    )

    print("Learned frequencies:")
    print(frequency_map)

    print("\nEncoded testing data:")
    print(test)


if __name__ == "__main__":
    main()