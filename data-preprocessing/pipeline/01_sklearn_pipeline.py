import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:

    X_train = pd.DataFrame({
        "amount": [100, 200, np.nan, 400, 500],
        "count_1h": [1, 2, 3, 4, 5],
        "constant": [1, 1, 1, 1, 1]
    })

    X_test = pd.DataFrame({
        "amount": [np.nan, 800],
        "count_1h": [6, 8],
        "constant": [1, 1]
    })

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "selector",
            VarianceThreshold(threshold=0.0)
        )
    ])

    pipeline.set_output(transform="pandas")

    X_train_processed = pipeline.fit_transform(
        X_train
    )

    X_test_processed = pipeline.transform(
        X_test
    )

    print("Training data:")
    print(X_train_processed)

    print("\nTesting data:")
    print(X_test_processed)

    print("\nSelected features:")
    print(pipeline.get_feature_names_out())

    print("\nLearned imputation values:")
    print(
        pipeline.named_steps["imputer"].statistics_
    )

    print("\nLearned training means:")
    print(
        pipeline.named_steps["scaler"].mean_
    )


if __name__ == "__main__":
    main()