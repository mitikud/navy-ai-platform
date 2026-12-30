import numpy as np
import pandas as pd

from navy_ai.outlier_models import (
    OutlierBounds,
    OutlierConfig,
    OutlierMethod
)


class OutlierHandler:

    def __init__(
        self,
        columns: list[str],
        config: OutlierConfig | None = None
    ):

        if not columns:
            raise ValueError(
                "At least one feature is required"
            )

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Feature columns must be unique"
            )

        self.columns = list(columns)

        self.config = config or OutlierConfig()

        self._bounds: dict[str, OutlierBounds] = {}

        self._fitted = False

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

        missing = set(self.columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        for column in self.columns:

            if not pd.api.types.is_numeric_dtype(
                df[column]
            ):
                raise ValueError(
                    f"{column} must be numerical"
                )

            values = df[column].to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            if np.isinf(values).any():
                raise ValueError(
                    f"{column} contains infinite values"
                )

    def _calculate_bounds(
        self,
        values: pd.Series
    ) -> OutlierBounds:

        method = self.config.method

        if method == OutlierMethod.IQR:

            q1 = float(values.quantile(0.25))

            q3 = float(values.quantile(0.75))

            iqr = q3 - q1

            lower = (
                q1 - self.config.iqr_multiplier * iqr
            )

            upper = (
                q3 + self.config.iqr_multiplier * iqr
            )

        elif method == OutlierMethod.ZSCORE:

            mean = float(values.mean())

            std = float(values.std(ddof=0))

            threshold = self.config.zscore_threshold

            lower = mean - threshold * std

            upper = mean + threshold * std

        else:

            tail = self.config.tail_probability

            lower = float(values.quantile(tail))

            upper = float(
                values.quantile(1 - tail)
            )

        return OutlierBounds(
            lower=lower,
            upper=upper
        )

    def fit(
        self,
        df: pd.DataFrame
    ) -> "OutlierHandler":

        self._fitted = False

        self._bounds = {}

        self._validate(df)

        bounds = {}

        for column in self.columns:

            values = df[column].dropna()

            if values.empty:
                raise ValueError(
                    f"{column} contains no valid values"
                )

            bounds[column] = (
                self._calculate_bounds(values)
            )

        self._bounds = bounds

        self._fitted = True

        return self

    def _require_fitted(self) -> None:

        if not self._fitted:
            raise RuntimeError(
                "OutlierHandler must be fitted first"
            )

    @property
    def bounds(self) -> dict[str, OutlierBounds]:

        self._require_fitted()

        return dict(self._bounds)

    def detect(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        result = pd.DataFrame(index=df.index)

        for column, bounds in self._bounds.items():

            values = df[column]

            mask = (
                (values < bounds.lower)
                | (values > bounds.upper)
            )

            result[column] = (
                mask.fillna(False).astype(bool)
            )

        return result

    def flag(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        result = df.copy()

        detected = self.detect(df)

        for column in self.columns:

            name = f"{column}_is_outlier"

            if name in result.columns:
                raise ValueError(
                    f"Output column already exists: {name}"
                )

            result[name] = (
                detected[column].astype("int8")
            )

        if "has_outlier" in result.columns:
            raise ValueError(
                "Output column already exists: has_outlier"
            )

        result["has_outlier"] = (
            detected.any(axis=1).astype("int8")
        )

        return result

    def clip(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        result = df.copy()

        for column, bounds in self._bounds.items():

            result[column] = (
                result[column]
                .astype("float64")
                .clip(
                    lower=bounds.lower,
                    upper=bounds.upper
                )
            )

        return result

    def report(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        detected = self.detect(df)

        return pd.DataFrame({
            "outlier_count": detected.sum(),

            "outlier_percentage": (
                detected.mean() * 100
            ),

            "missing_count": (
                df[self.columns].isna().sum()
            )
        })