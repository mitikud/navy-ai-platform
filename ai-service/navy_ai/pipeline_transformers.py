import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from navy_ai.pipeline_models import PipelineConfig


class FeatureSchemaValidator:

    def __init__(
        self,
        config: PipelineConfig
    ):

        self.config = config

    def validate(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Expected a pandas DataFrame"
            )

        if X.empty:
            raise ValueError(
                "Dataset cannot be empty"
            )

        if not X.columns.is_unique:
            raise ValueError(
                "Duplicate input columns"
            )

        if not X.index.is_unique:
            raise ValueError(
                "Duplicate row identifiers"
            )

        expected = set(
            self.config.input_features
        )

        actual = set(X.columns)

        missing = expected - actual

        unexpected = actual - expected

        if missing or unexpected:
            raise ValueError(
                f"Schema mismatch. "
                f"Missing: {sorted(missing)}. "
                f"Unexpected: {sorted(unexpected)}"
            )

        result = X[
            list(self.config.input_features)
        ].copy()

        # Validate numerical columns.
        for column in self.config.numerical_features:

            if (
                not pd.api.types.is_numeric_dtype(
                    result[column]
                )
                or pd.api.types.is_complex_dtype(
                    result[column]
                )
            ):
                raise ValueError(
                    f"{column} must be numerical"
                )

            values = result[column].to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            if np.isinf(values).any():
                raise ValueError(
                    f"{column} contains infinity"
                )

            result[column] = values

        # Validate categorical columns.
        for column in self.config.categorical_features:

            nonmissing = result[column].dropna()

            if not nonmissing.map(
                lambda value: isinstance(value, str)
            ).all():

                raise ValueError(
                    f"{column} must contain strings"
                )

            result[column] = (
                result[column]
                .astype("string")
                .replace("", pd.NA)
            )

        # Validate binary features.
        for column in self.config.binary_features:

            if not result[column].isin([0, 1]).all():

                raise ValueError(
                    f"{column} must contain 0 or 1"
                )

            result[column] = result[column].astype(
                "int8"
            )

        return result


class NumericalImputer(
    TransformerMixin,
    BaseEstimator
):

    def __init__(self, columns):

        self.columns = columns

    def fit(self, X, y=None):

        medians = {}

        for column in self.columns:

            if X[column].isna().all():

                raise ValueError(
                    f"{column} has no observed values"
                )

            medians[column] = float(
                X[column].median()
            )

        self.medians_ = medians

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            "medians_"
        )

        result = X.copy()

        for column, median in self.medians_.items():

            result[column] = (
                result[column].fillna(median)
            )

        return result

    def report(self) -> pd.DataFrame:

        check_is_fitted(
            self,
            "medians_"
        )

        return pd.DataFrame({
            "feature": list(self.medians_),
            "training_median": list(
                self.medians_.values()
            )
        })