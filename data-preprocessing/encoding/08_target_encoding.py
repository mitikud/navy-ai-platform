import pandas as pd

from sklearn.preprocessing import TargetEncoder


def main() -> None:

    # Independent synthetic observations
    channels = (
        ["MOBILE"] * 600
        + ["WEB"] * 250
        + ["ATM"] * 100
        + ["BRANCH"] * 50
    )

    labels = (
        [1] * 12 + [0] * 588
        + [1] * 10 + [0] * 240
        + [1] * 1 + [0] * 99
        + [1] * 1 + [0] * 49
    )

    train = pd.DataFrame({
        "channel": channels
    })

    y_train = pd.Series(labels)

    test = pd.DataFrame({
        "channel": [
            "MOBILE",
            "WEB",
            "ATM",
            "VOICE"
        ]
    })

    encoder = TargetEncoder(
        target_type="binary",
        smooth=20.0,
        cv=5,
        shuffle=True,
        random_state=42
    )

    # Cross-fitted training representations
    X_train = encoder.fit_transform(
        train,
        y_train
    )

    # Transform unseen observations
    X_test = encoder.transform(test)

    print("Global target mean:")
    print(encoder.target_mean_)

    print("\nTraining shape:")
    print(X_train.shape)

    print("\nEncoded testing data:")

    result = test.copy()

    result["target_encoded"] = X_test.ravel()

    print(result)


if __name__ == "__main__":
    main()