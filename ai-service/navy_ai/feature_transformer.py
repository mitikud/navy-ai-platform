import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    PowerTransformer,
    QuantileTransformer
)

from navy_ai.transformation_models import (
    TransformationConfig,
    TransformationMethod
)


class FeatureTransformer:

    def __init__(
        self,
        configurations: list[TransformationConfig]
    ):

        if not configurations:

            raise ValueError(
                "At least one configuration is required"
            )

        columns = [
            config.column
            for config in configurations
        ]

        if len(columns) != len(set(columns)):

            raise ValueError(
                "Feature columns must be unique"
            )

        self.configurations = tuple(
            configurations
        )

        self._transformers = {}

        self._fitted = False

    @property
    def feature_names(self) -> list[str]:

        return [
            config.column
            for config in self.configurations
        ]

    def _validate(
        self,
        df: pd.DataFrame
    ) -> None:

        if df.empty:

            raise ValueError(
                "Dataset cannot be empty"
            )

        if not df.columns.is_unique:

            raise ValueError(
                "Dataset columns must be unique"
            )

        missing = (
            set(self.feature_names)
            - set(df.columns)
        )

        if missing:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        for column in self.feature_names:

            series = df[column]

            if (
                not pd.api.types.is_numeric_dtype(series)
                or pd.api.types.is_complex_dtype(series)
            ):

                raise ValueError(
                    f"{column} must contain real numbers"
                )

            values = series.to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            if not np.isfinite(values).all():

                raise ValueError(
                    f"{column} contains missing "
                    "or infinite values"
                )

    @staticmethod
    def _values(
        df: pd.DataFrame,
        column: str
    ) -> np.ndarray:

        return df[column].to_numpy(
            dtype=np.float64
        ).reshape(-1, 1)

    @staticmethod
    def _validate_domain(
        values: np.ndarray,
        config: TransformationConfig
    ) -> None:

        method = config.method

        if method == TransformationMethod.LOG1P:

            if np.any(values < 0):

                raise ValueError(
                    f"{config.column}: "
                    "Log1p requires nonnegative values"
                )

        if method == TransformationMethod.BOX_COX:

            if np.any(values <= 0):

                raise ValueError(
                    f"{config.column}: "
                    "Box-Cox requires positive values"
                )

    @staticmethod
    def _create_transformer(
        config: TransformationConfig,
        row_count: int
    ):

        method = config.method

        if method == TransformationMethod.STANDARD:

            return StandardScaler()

        if method == TransformationMethod.MIN_MAX:

            return MinMaxScaler(
                feature_range=config.feature_range,
                clip=config.clip
            )

        if method == TransformationMethod.ROBUST:

            return RobustScaler(
                quantile_range=config.quantile_range
            )

        if method == TransformationMethod.MAX_ABS:

            return MaxAbsScaler()

        if method == TransformationMethod.BOX_COX:

            return PowerTransformer(
                method="box-cox",
                standardize=config.standardize
            )

        if method == TransformationMethod.YEO_JOHNSON:

            return PowerTransformer(
                method="yeo-johnson",
                standardize=config.standardize
            )

        if method in (
            TransformationMethod.QUANTILE_UNIFORM,
            TransformationMethod.QUANTILE_NORMAL
        ):

            distribution = (
                "uniform"
                if method == TransformationMethod.QUANTILE_UNIFORM
                else "normal"
            )

            return QuantileTransformer(
                n_quantiles=min(
                    config.n_quantiles,
                    row_count,
                    10000
                ),

                output_distribution=distribution,

                subsample=10000,

                random_state=config.random_state
            )

        # Stateless transformations
        return None

    def fit(
        self,
        df: pd.DataFrame
    ) -> "FeatureTransformer":

        self._fitted = False

        self._transformers = {}

        self._validate(df)

        fitted = {}

        for config in self.configurations:

            values = self._values(
                df,
                config.column
            )

            self._validate_domain(
                values,
                config
            )

            if config.method in (
                TransformationMethod.BOX_COX,
                TransformationMethod.YEO_JOHNSON
            ):

                if np.ptp(values) == 0:

                    raise ValueError(
                        f"{config.column}: "
                        "Power transformation requires "
                        "nonconstant training data"
                    )

            transformer = self._create_transformer(
                config,
                len(df)
            )

            if transformer is not None:

                transformer.fit(values)

            fitted[config.column] = transformer

        self._transformers = fitted

        self._fitted = True

        return self

    def _require_fitted(self) -> None:

        if not self._fitted:

            raise RuntimeError(
                "FeatureTransformer must be fitted first"
            )

    def transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        result = pd.DataFrame(
            index=df.index
        )

        for config in self.configurations:

            column = config.column

            values = self._values(
                df,
                column
            )

            self._validate_domain(
                values,
                config
            )

            transformer = self._transformers[column]

            if config.method == TransformationMethod.LOG1P:

                transformed = np.log1p(values)

            elif config.method == TransformationMethod.PASSTHROUGH:

                transformed = values.copy()

            else:

                transformed = transformer.transform(
                    values
                )

            if not np.isfinite(transformed).all():

                raise ValueError(
                    f"{column}: transformation "
                    "produced nonfinite values"
                )

            result[column] = transformed.ravel()

        return result[self.feature_names]

    def fit_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        return self.fit(df).transform(df)

    def inverse_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        result = pd.DataFrame(
            index=df.index
        )

        for config in self.configurations:

            column = config.column

            if config.method in (
                TransformationMethod.QUANTILE_NORMAL,
                TransformationMethod.QUANTILE_UNIFORM
            ) or config.clip:

                raise ValueError(
                    f"{column}: exact inversion "
                    "is not guaranteed"
                )

            values = self._values(
                df,
                column
            )

            transformer = self._transformers[column]

            if config.method == TransformationMethod.LOG1P:

                restored = np.expm1(values)

            elif config.method == TransformationMethod.PASSTHROUGH:

                restored = values.copy()

            else:

                restored = transformer.inverse_transform(
                    values
                )

            if not np.isfinite(restored).all():

                raise ValueError(
                    f"{column}: inverse transformation "
                    "produced nonfinite values"
                )

            result[column] = restored.ravel()

        return result[self.feature_names]

    def report(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        transformed = self.transform(df)

        records = []

        for config in self.configurations:

            column = config.column

            original = self._values(
                df,
                column
            )

            scaled = transformed[column].to_numpy()

            records.append({

                "feature": column,

                "method": config.method.value,

                "original_min": float(original.min()),

                "original_max": float(original.max()),

                "original_mean": float(original.mean()),

                "original_std": float(original.std()),

                "transformed_min": float(scaled.min()),

                "transformed_max": float(scaled.max()),

                "transformed_mean": float(scaled.mean()),

                "transformed_std": float(scaled.std())
            })

        return pd.DataFrame(records).set_index(
            "feature"
        )