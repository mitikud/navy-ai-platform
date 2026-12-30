import numpy as np
import pandas as pd

from sklearn.decomposition import (
    PCA,
    TruncatedSVD
)

from sklearn.preprocessing import StandardScaler

from navy_ai.feature_selector import (
    validate_numeric_frame
)

from navy_ai.selection_models import (
    ReductionConfig,
    ReductionMethod
)


class DimensionalityReducer:

    def __init__(
        self,
        config: ReductionConfig
    ):

        self.config = config

        self._scaler = None
        self._reducer = None
        self._columns = None

    def fit(
        self,
        X: pd.DataFrame
    ) -> "DimensionalityReducer":

        self._scaler = None
        self._reducer = None
        self._columns = None

        values = validate_numeric_frame(X)

        if len(X) < 2:
            raise ValueError(
                "At least two observations are required"
            )

        maximum = min(values.shape)

        if self.config.n_components > maximum:

            raise ValueError(
                f"Maximum components: {maximum}"
            )

        if np.all(np.ptp(values, axis=0) == 0):
            raise ValueError(
                "Dataset has no feature variation"
            )

        scaler = None

        if self.config.standardize:

            scaler = StandardScaler()

            values = scaler.fit_transform(values)

        if self.config.method == ReductionMethod.PCA:

            reducer = PCA(
                n_components=self.config.n_components,
                svd_solver="full"
            )

        else:

            if values.shape[1] < 2:
                raise ValueError(
                    "SVD requires at least two features"
                )

            reducer = TruncatedSVD(
                n_components=self.config.n_components,
                random_state=self.config.random_state
            )

        reducer.fit(values)

        self._scaler = scaler
        self._reducer = reducer
        self._columns = X.columns.tolist()

        return self

    def _require_fitted(self) -> None:

        if self._reducer is None:
            raise RuntimeError(
                "DimensionalityReducer must be fitted first"
            )

    @property
    def component_names(self) -> list[str]:

        self._require_fitted()

        prefix = (
            "PC"
            if self.config.method == ReductionMethod.PCA
            else "SVD"
        )

        count = self._reducer.components_.shape[0]

        return [
            f"{prefix}{i + 1}"
            for i in range(count)
        ]

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        validate_numeric_frame(X)

        if set(X.columns) != set(self._columns):
            raise ValueError("Input schema mismatch")

        values = X[self._columns].to_numpy(
            dtype=np.float64
        )

        if self._scaler is not None:
            values = self._scaler.transform(values)

        transformed = self._reducer.transform(
            values
        )

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Nonfinite reduced features"
            )

        return pd.DataFrame(
            transformed,
            columns=self.component_names,
            index=X.index
        )

    def fit_transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        return self.fit(X).transform(X)

    def inverse_transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        validate_numeric_frame(X)

        if X.columns.tolist() != self.component_names:
            raise ValueError(
                "Invalid component schema"
            )

        reconstructed = (
            self._reducer.inverse_transform(
                X.to_numpy(dtype=np.float64)
            )
        )

        if self._scaler is not None:

            reconstructed = (
                self._scaler.inverse_transform(
                    reconstructed
                )
            )

        return pd.DataFrame(
            reconstructed,
            columns=self._columns,
            index=X.index
        )

    def explained_variance_report(
        self
    ) -> pd.DataFrame:

        self._require_fitted()

        ratios = (
            self._reducer.explained_variance_ratio_
        )

        return pd.DataFrame({
            "component": self.component_names,
            "explained_variance_ratio": ratios,
            "cumulative_variance": np.cumsum(ratios)
        })

    def component_report(self) -> pd.DataFrame:

        self._require_fitted()

        return pd.DataFrame(
            self._reducer.components_,
            columns=self._columns,
            index=self.component_names
        )