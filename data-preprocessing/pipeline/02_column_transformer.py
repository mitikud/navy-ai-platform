import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)


def main() -> None:

    X = pd.DataFrame({
        "amount": [100, 500, np.nan, 1000],
        "count_1h": [1, 5, 3, 10],
        "channel": [
            "MOBILE",
            "WEB",
            np.nan,
            "BRANCH"
        ],
        "new_device": [0, 1, 0, 1]
    })

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    transformer = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            ["amount", "count_1h"]
        ),
        (
            "categorical",
            categorical_pipeline,
            ["channel"]
        ),
        (
            "binary",
            "passthrough",
            ["new_device"]
        )
    ], remainder="drop")

    transformer.set_output(transform="pandas")

    result = transformer.fit_transform(X)

    print("Processed dataset:")
    print(result)

    print("\nFeature names:")
    print(transformer.get_feature_names_out())


if __name__ == "__main__":
    main()