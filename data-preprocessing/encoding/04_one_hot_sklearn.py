import pandas as pd

from sklearn.preprocessing import OneHotEncoder


def main() -> None:

    train = pd.DataFrame({
        "channel": [
            "MOBILE", "WEB", "ATM",
            "BRANCH", "MOBILE"
        ]
    })

    test = pd.DataFrame({
        "channel": [
            "WEB", "MOBILE", "VOICE"
        ]
    })

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=int
    )

    # Learn categories from training data
    encoder.fit(train)

    train_encoded = encoder.transform(train)

    test_encoded = encoder.transform(test)

    feature_names = (
        encoder.get_feature_names_out()
    )

    print("Learned categories:")
    print(encoder.categories_)

    print("\nFeature names:")
    print(feature_names)

    print("\nTraining dataset:")
    print(pd.DataFrame(
        train_encoded,
        columns=feature_names
    ))

    print("\nTesting dataset:")
    print(pd.DataFrame(
        test_encoded,
        columns=feature_names
    ))


if __name__ == "__main__":
    main()