import pandas as pd

from sklearn.preprocessing import OneHotEncoder

from navy_ai.encoding_models import (
    EncodingConfig,
    EncodingMethod
)


class CategoricalEncoder:

    MISSING = "__MISSING__"

    UNKNOWN = "__UNKNOWN__"

    def __init__(
        self,
        configurations: list[EncodingConfig]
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
                "Encoding columns must be unique"
            )

        self.configurations = tuple(
            configurations
        )

        self._known_categories = {}

        self._one_hot_encoders = {}

        self._ordinal_maps = {}

        self._frequency_maps = {}

        self._feature_names = []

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

        required = {
            config.column
            for config in self.configurations
        }

        missing = required - set(df.columns)

        if missing:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

    def _normalize(
        self,
        series: pd.Series
    ) -> pd.Series:

        non_missing = series.dropna()

        # Prevent accidental conversion of numerical IDs
        if not non_missing.map(
            lambda value: isinstance(value, str)
        ).all():

            raise ValueError(
                "Categorical values must be strings"
            )

        normalized = series.astype("string")

        # Reserved values must not appear in raw input
        if normalized.isin([
            self.MISSING,
            self.UNKNOWN
        ]).any():

            raise ValueError(
                "Input contains reserved category names"
            )

        return normalized.fillna(self.MISSING)

    def _map_unknown(
        self,
        column: str,
        series: pd.Series
    ) -> pd.Series:

        known = self._known_categories[column]

        allowed = known | {self.MISSING}

        return series.where(
            series.isin(allowed),
            self.UNKNOWN
        )

    def fit(
        self,
        df: pd.DataFrame
    ) -> "CategoricalEncoder":

        self._fitted = False

        self._validate(df)

        self._known_categories = {}

        self._one_hot_encoders = {}

        self._ordinal_maps = {}

        self._frequency_maps = {}

        self._feature_names = []

        for config in self.configurations:

            column = config.column

            values = self._normalize(
                df[column]
            )

            known = set(
                values.unique()
            ) - {self.MISSING}

            if config.method == EncodingMethod.ORDINAL:

                known = set(
                    config.ordinal_categories
                )

                unexpected = (
                    set(values.unique())
                    - known
                    - {self.MISSING}
                )

                if unexpected:

                    raise ValueError(
                        f"Invalid ordinal categories: "
                        f"{sorted(unexpected)}"
                    )

            self._known_categories[column] = known

            if config.method == EncodingMethod.ONE_HOT:

                categories = sorted(
                    known
                    | {self.MISSING, self.UNKNOWN}
                )

                encoder = OneHotEncoder(
                    categories=[categories],

                    handle_unknown="error",

                    sparse_output=False,

                    dtype="int8"
                )

                encoder.fit(
                    values.to_frame(column)
                )

                self._one_hot_encoders[column] = (
                    encoder
                )

                self._feature_names.extend(
                    encoder
                    .get_feature_names_out()
                    .tolist()
                )

            elif config.method == EncodingMethod.ORDINAL:

                mapping = {
                    category: index

                    for index, category

                    in enumerate(
                        config.ordinal_categories
                    )
                }

                mapping[self.UNKNOWN] = -1

                mapping[self.MISSING] = -2

                self._ordinal_maps[column] = mapping

                self._feature_names.append(
                    f"{column}_ordinal"
                )

            elif config.method == EncodingMethod.FREQUENCY:

                self._frequency_maps[column] = (
                    values
                    .value_counts(normalize=True)
                    .to_dict()
                )

                self._feature_names.append(
                    f"{column}_frequency"
                )

        if len(self._feature_names) != len(
            set(self._feature_names)
        ):

            raise ValueError(
                "Encoded feature names must be unique"
            )

        self._fitted = True

        return self

    def _require_fitted(self) -> None:

        if not self._fitted:

            raise RuntimeError(
                "CategoricalEncoder must be fitted first"
            )

    @property
    def feature_names(self) -> list[str]:

        self._require_fitted()

        return list(self._feature_names)

    def transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        parts = []

        for config in self.configurations:

            column = config.column

            values = self._normalize(
                df[column]
            )

            values = self._map_unknown(
                column,
                values
            )

            if config.method == EncodingMethod.ONE_HOT:

                encoder = (
                    self._one_hot_encoders[column]
                )

                matrix = encoder.transform(
                    values.to_frame(column)
                )

                encoded = pd.DataFrame(
                    matrix,

                    columns=(
                        encoder.get_feature_names_out()
                    ),

                    index=df.index
                )

            elif config.method == EncodingMethod.ORDINAL:

                encoded = pd.DataFrame({

                    f"{column}_ordinal": (
                        values
                        .map(self._ordinal_maps[column])
                        .astype("int64")
                    )

                }, index=df.index)

            else:

                encoded = pd.DataFrame({

                    f"{column}_frequency": (
                        values
                        .map(self._frequency_maps[column])
                        .fillna(0.0)
                        .astype("float64")
                    )

                }, index=df.index)

            parts.append(encoded)

        result = pd.concat(
            parts,
            axis=1
        )

        return result[self._feature_names]

    def fit_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        return self.fit(df).transform(df)

    def unknown_report(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        self._validate(df)

        records = []

        for config in self.configurations:

            column = config.column

            values = self._normalize(
                df[column]
            )

            mapped = self._map_unknown(
                column,
                values
            )

            unknown_count = int(
                (mapped == self.UNKNOWN).sum()
            )

            missing_count = int(
                (mapped == self.MISSING).sum()
            )

            records.append({

                "column": column,

                "unknown_count": unknown_count,

                "missing_count": missing_count,

                "unknown_percentage": (
                    unknown_count / len(df) * 100
                ),

                "missing_percentage": (
                    missing_count / len(df) * 100
                )
            })

        return pd.DataFrame(records).set_index(
            "column"
        )