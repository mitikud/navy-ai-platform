import pandas as pd

from sklearn.preprocessing import OrdinalEncoder


def main() -> None:

    train = pd.DataFrame({
        "risk_level": [
            "LOW",
            "MEDIUM",
            "HIGH",
            "CRITICAL",
            "LOW"
        ]
    })

    test = pd.DataFrame({
        "risk_level": [
            "HIGH",
            "LOW",
            "UNKNOWN"
        ]
    })

    encoder = OrdinalEncoder(
        categories=[[
            "LOW",
            "MEDIUM",
            "HIGH",
            "CRITICAL"
        ]],

        handle_unknown="use_encoded_value",

        unknown_value=-1,

        dtype=int
    )

    encoder.fit(train)

    print("Training data:")
    print(encoder.transform(train))

    print("\nTesting data:")
    print(encoder.transform(test))

    print("\nConfigured order:")
    print(encoder.categories_)


if __name__ == "__main__":
    main()