import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class LogTransformer(
    TransformerMixin,
    BaseEstimator
):

    def __init__(self, columns):

        self.columns = columns

    def fit(self, X, y=None):

        missing = set(self.columns) - set(X.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            "feature_names_in_"
        )

        if list(X.columns) != list(
            self.feature_names_in_
        ):
            raise ValueError("Input schema mismatch")

        result = X.copy()

        for column in self.columns:

            values = result[column].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid values in {column}"
                )

            if (values < 0).any():
                raise ValueError(
                    f"{column} contains negative values"
                )

            result[column] = np.log1p(values)

        return result

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(
            self,
            "feature_names_in_"
        )

        return self.feature_names_in_.copy()


def main() -> None:

    X = pd.DataFrame({
        "amount": [100, 500, 1000],
        "count_1h": [1, 5, 10]
    })

    transformer = LogTransformer(
        columns=["amount"]
    )

    print(transformer.fit_transform(X))

    print("\nParameters:")
    print(transformer.get_params())


if __name__ == "__main__":
    main()