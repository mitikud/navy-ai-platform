import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer


def main() -> None:

    train = pd.DataFrame({
        "age": [25, np.nan, 45, 55, 30],

        "income": [
            45000, 75000, np.nan, 120000, 60000
        ],

        "channel": [
            "MOBILE", "WEB", np.nan, "MOBILE", "WEB"
        ]
    })

    test = pd.DataFrame({
        "age": [np.nan, 40],

        "income": [200000, np.nan],

        "channel": [np.nan, "ATM"]
    })

    numerical_columns = ["age", "income"]

    categorical_columns = ["channel"]

    # Learn numerical medians from training data
    numerical_imputer = SimpleImputer(
        strategy="median"
    )

    numerical_imputer.fit(
        train[numerical_columns]
    )

    # Learn an explicit missing-category replacement
    categorical_imputer = SimpleImputer(
        strategy="constant",
        fill_value="UNKNOWN"
    )

    categorical_imputer.fit(
        train[categorical_columns]
    )

    train_clean = train.copy()

    test_clean = test.copy()

    # Transform training data
    train_clean[numerical_columns] = (
        numerical_imputer.transform(
            train[numerical_columns]
        )
    )

    train_clean[categorical_columns] = (
        categorical_imputer.transform(
            train[categorical_columns]
        )
    )

    # Transform test data without refitting
    test_clean[numerical_columns] = (
        numerical_imputer.transform(
            test[numerical_columns]
        )
    )

    test_clean[categorical_columns] = (
        categorical_imputer.transform(
            test[categorical_columns]
        )
    )

    print("Learned numerical medians:")

    print(numerical_imputer.statistics_)

    print("\nClean training dataset:")

    print(train_clean)

    print("\nClean testing dataset:")

    print(test_clean)

    # Validate results
    assert not train_clean.isna().any().any()

    assert not test_clean.isna().any().any()

    print("\nValidation passed")


if __name__ == "__main__":
    main()