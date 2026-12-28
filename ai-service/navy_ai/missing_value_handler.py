import pandas as pd

from sklearn.impute import SimpleImputer


class MissingValueHandler:

    def __init__(
        self,
        numerical_columns: list[str],
        categorical_columns: list[str]
    ):

        columns = numerical_columns + categorical_columns

        if not columns:

            raise ValueError(
                "At least one feature is required"
            )

        if len(columns) != len(set(columns)):

            raise ValueError(
                "Feature columns must be unique"
            )

        self.numerical_columns = list(
            numerical_columns
        )

        self.categorical_columns = list(
            categorical_columns
        )

        self.numerical_imputer = SimpleImputer(
            strategy="median"
        )

        self.categorical_imputer = SimpleImputer(
            strategy="constant",
            fill_value="UNKNOWN"
        )

        self._fitted = False

    def _validate(
        self,
        df: pd.DataFrame
    ) -> None:

        required = set(
            self.numerical_columns
            + self.categorical_columns
        )

        missing = required - set(df.columns)

        if missing:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        if df.empty:

            raise ValueError(
                "Dataset cannot be empty"
            )

        if not df.columns.is_unique:

            raise ValueError(
                "Dataset columns must be unique"
            )

    def _prepare_categorical(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        # Normalize missing categorical values
        return (
            df[self.categorical_columns]
            .astype("object")
            .where(
                df[self.categorical_columns].notna(),
                float("nan")
            )
        )

    def fit(
        self,
        df: pd.DataFrame
    ) -> "MissingValueHandler":

        self._fitted = False

        self._validate(df)

        if self.numerical_columns:

            numerical = df[self.numerical_columns]

            if numerical.isna().all().any():

                raise ValueError(
                    "Numerical features cannot be "
                    "entirely missing during training"
                )

            self.numerical_imputer.fit(
                numerical
            )

        if self.categorical_columns:

            self.categorical_imputer.fit(
                self._prepare_categorical(df)
            )

        self._fitted = True

        return self

    def transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        if not self._fitted:

            raise RuntimeError(
                "MissingValueHandler must be fitted first"
            )

        self._validate(df)

        result = df.copy()

        if self.numerical_columns:

            result[self.numerical_columns] = (
                self.numerical_imputer.transform(
                    df[self.numerical_columns]
                )
            )

        if self.categorical_columns:

            result[self.categorical_columns] = (
                self.categorical_imputer.transform(
                    self._prepare_categorical(df)
                )
            )

        return result

    def fit_transform(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        return self.fit(df).transform(df)

    def missing_report(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        self._validate(df)

        return pd.DataFrame({
            "missing_count": df.isna().sum(),

            "missing_percentage": (
                df.isna().mean() * 100
            )
        })