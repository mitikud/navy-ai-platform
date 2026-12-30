import numpy as np
import pandas as pd

from navy_ai.feature_transformer import (
    FeatureTransformer
)

from navy_ai.transformation_models import (
    TransformationConfig,
    TransformationMethod
)


def main() -> None:

    train = pd.DataFrame({

        "amount_cents": [
            10000, 20000, 30000,
            50000, 100000, 500000
        ],

        "annual_income": [
            45000, 60000, 75000,
            90000, 120000, 250000
        ],

        "credit_score": [
            600, 650, 700,
            720, 780, 850
        ],

        "count_1h": [
            0, 1, 2, 3, 5, 20
        ],

        "amount_deviation_cents": [
            -20000, -5000, 0,
            10000, 50000, 200000
        ],

        "new_device": [
            0, 0, 1, 0, 1, 1
        ]
    })

    test = pd.DataFrame({

        "amount_cents": [
            25000, 1000000
        ],

        "annual_income": [
            80000, 300000
        ],

        "credit_score": [
            710, 800
        ],

        "count_1h": [
            2, 50
        ],

        "amount_deviation_cents": [
            -1000, 500000
        ],

        "new_device": [
            0, 1
        ]
    })

    transformer = FeatureTransformer([

        TransformationConfig(
            column="amount_cents",
            method=TransformationMethod.LOG1P
        ),

        TransformationConfig(
            column="annual_income",
            method=TransformationMethod.ROBUST
        ),

        TransformationConfig(
            column="credit_score",
            method=TransformationMethod.MIN_MAX
        ),

        TransformationConfig(
            column="count_1h",
            method=TransformationMethod.LOG1P
        ),

        TransformationConfig(
            column="amount_deviation_cents",
            method=TransformationMethod.YEO_JOHNSON
        ),

        TransformationConfig(
            column="new_device",
            method=TransformationMethod.PASSTHROUGH
        )
    ])

    X_train = transformer.fit_transform(train)

    X_test = transformer.transform(test)

    print("Original training data:")
    print(train)

    print("\nTransformed training data:")
    print(X_train.round(4))

    print("\nTransformed testing data:")
    print(X_test.round(4))

    print("\nTransformation report:")
    print(transformer.report(test).round(4))

    restored = transformer.inverse_transform(
        X_test
    )

    print("\nRestored testing data:")
    print(restored.round(4))

    np.testing.assert_allclose(
        restored.to_numpy(),
        test.to_numpy(),
        rtol=1e-6,
        atol=1e-6
    )

    assert X_train.columns.equals(
        X_test.columns
    )

    print("\nValidation successful")


if __name__ == "__main__":
    main()