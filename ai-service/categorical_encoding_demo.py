import pandas as pd

from navy_ai.categorical_encoder import (
    CategoricalEncoder
)

from navy_ai.encoding_models import (
    EncodingConfig,
    EncodingMethod
)


def main() -> None:

    train = pd.DataFrame({

        "channel": [
            "MOBILE",
            "WEB",
            "ATM",
            "BRANCH",
            "MOBILE"
        ],

        "account_type": [
            "CHECKING",
            "SAVINGS",
            "CHECKING",
            "BOTH",
            "CHECKING"
        ],

        "risk_level": [
            "LOW",
            "MEDIUM",
            "HIGH",
            "LOW",
            "MEDIUM"
        ]
    })

    test = pd.DataFrame({

        "channel": [
            "MOBILE",
            "VOICE",
            None
        ],

        "account_type": [
            "CHECKING",
            "BUSINESS",
            "SAVINGS"
        ],

        "risk_level": [
            "HIGH",
            "CRITICAL",
            None
        ]
    })

    encoder = CategoricalEncoder([

        EncodingConfig(
            column="channel",
            method=EncodingMethod.ONE_HOT
        ),

        EncodingConfig(
            column="account_type",
            method=EncodingMethod.FREQUENCY
        ),

        EncodingConfig(
            column="risk_level",
            method=EncodingMethod.ORDINAL,

            ordinal_categories=(
                "LOW",
                "MEDIUM",
                "HIGH"
            )
        )
    ])

    X_train = encoder.fit_transform(train)

    X_test = encoder.transform(test)

    print("Feature names:")
    print(encoder.feature_names)

    print("\nTraining features:")
    print(X_train.to_string(index=False))

    print("\nTesting features:")
    print(X_test.to_string(index=False))

    print("\nUnknown category report:")
    print(encoder.unknown_report(test))

    assert X_train.columns.equals(
        X_test.columns
    )

    assert not X_test.isna().any().any()

    print("\nValidation successful")


if __name__ == "__main__":
    main()