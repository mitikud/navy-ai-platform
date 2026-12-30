import numpy as np
import pandas as pd
from navy_ai.sklearn_compat import (
    create_l1_logistic_regression
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod
)


def validate_numeric_frame(
    X: pd.DataFrame
) -> np.ndarray:

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a DataFrame")

    if X.empty:
        raise ValueError("Dataset cannot be empty")

    if not X.columns.is_unique:
        raise ValueError("Duplicate feature names")

    if not all(
        isinstance(column, str)
        for column in X.columns
    ):
        raise ValueError(
            "Feature names must be strings"
        )

    for column in X.columns:

        if (
            not pd.api.types.is_numeric_dtype(X[column])
            or pd.api.types.is_complex_dtype(X[column])
        ):
            raise ValueError(
                f"{column} must contain real numbers"
            )

    values = X.to_numpy(
        dtype=np.float64,
        na_value=np.nan
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Dataset contains missing or infinite values"
        )

    return values


class FeatureSelector:

    UNSUPERVISED = {
        SelectionMethod.VARIANCE,
        SelectionMethod.CORRELATION
    }

    FORBIDDEN_FEATURES = {
        "is_fraud",
        "transaction_id",
        "customer_id",
        "timestamp"
    }

    def __init__(
        self,
        config: SelectionConfig
    ):

        self.config = config

        self._selected = None
        self._input_columns = None
        self._report = None

    @staticmethod
    def _validate_target(
        X: pd.DataFrame,
        y
    ) -> np.ndarray:

        if y is None:
            raise ValueError("Target is required")

        if isinstance(y, pd.Series):

            if not X.index.equals(y.index):
                raise ValueError(
                    "Feature and target indexes differ"
                )

        target = np.asarray(y)

        if target.ndim != 1:
            raise ValueError(
                "Target must be one-dimensional"
            )

        if len(target) != len(X):
            raise ValueError(
                "Feature and target lengths differ"
            )

        if not np.isin(target, [0, 1]).all():
            raise ValueError(
                "Expected binary fraud labels"
            )

        if len(np.unique(target)) != 2:
            raise ValueError(
                "Both target classes are required"
            )

        return target.astype(int)

    def _top_k(
        self,
        scores: np.ndarray
    ) -> np.ndarray:

        # Stable ordering makes ties deterministic.
        scores = np.where(
            np.isnan(scores),
            -np.inf,
            scores
        )

        indices = np.argsort(
            -scores,
            kind="stable"
        )

        mask = np.zeros(
            len(scores),
            dtype=bool
        )

        mask[indices[:self.config.k]] = True

        return mask

    def fit(
        self,
        X: pd.DataFrame,
        y=None
    ) -> "FeatureSelector":

        # Invalidate any previously fitted state.
        self._selected = None
        self._input_columns = None
        self._report = None

        values = validate_numeric_frame(X)

        forbidden = (
            set(X.columns)
            & self.FORBIDDEN_FEATURES
        )

        if forbidden:
            raise ValueError(
                f"Forbidden features: {sorted(forbidden)}"
            )

        method = self.config.method

        if method not in self.UNSUPERVISED:

            target = self._validate_target(X, y)

            if self.config.k > X.shape[1]:
                raise ValueError(
                    "k exceeds the number of features"
                )

        if method == SelectionMethod.VARIANCE:

            selector = VarianceThreshold(
                threshold=self.config.variance_threshold
            )

            selector.fit(values)

            scores = selector.variances_

            mask = selector.get_support()

        elif method == SelectionMethod.CORRELATION:

            correlation = X.corr().abs()

            selected = []

            scores = np.zeros(X.shape[1])

            mask = np.zeros(
                X.shape[1],
                dtype=bool
            )

            for i, column in enumerate(X.columns):

                # Constant columns contain no variation.
                if X[column].nunique() <= 1:
                    continue

                maximum = max(
                    (
                        correlation.loc[column, previous]
                        for previous in selected
                    ),
                    default=0.0
                )

                scores[i] = maximum

                if maximum < self.config.correlation_threshold:

                    selected.append(column)

                    mask[i] = True

        elif method == SelectionMethod.CHI_SQUARE:

            if np.any(values < 0):
                raise ValueError(
                    "Chi-square requires nonnegative values"
                )

            scores, _ = chi2(values, target)

            mask = self._top_k(scores)

        elif method == SelectionMethod.ANOVA:

            # Exclude constants from the F-test.
            varying = np.ptp(
                values,
                axis=0
            ) > 0

            if varying.sum() < self.config.k:
                raise ValueError(
                    "Not enough nonconstant features"
                )

            scores = np.full(
                X.shape[1],
                np.nan
            )

            scores[varying], _ = f_classif(
                values[:, varying],
                target
            )

            mask = self._top_k(scores)

        elif method == SelectionMethod.MUTUAL_INFORMATION:

            # Treat binary columns as discrete features.
            discrete = np.array([
                X[column].isin([0, 1]).all()
                for column in X.columns
            ])

            scores = mutual_info_classif(
                values,
                target,
                discrete_features=discrete,
                random_state=self.config.random_state
            )

            mask = self._top_k(scores)

        elif method == SelectionMethod.RFE:

            scaled = StandardScaler().fit_transform(
                values
            )

            estimator = LogisticRegression(
                max_iter=2000,
                random_state=self.config.random_state
            )

            selector = RFE(
                estimator=estimator,
                n_features_to_select=self.config.k,
                step=1
            )

            selector.fit(scaled, target)

            scores = 1.0 / selector.ranking_

            mask = selector.support_

        elif method == SelectionMethod.L1:

            scaled = StandardScaler().fit_transform(values)

            # model = LogisticRegression(
            #     l1_ratio=1.0,
            #     solver="saga",
            #     alpha=1.0 / self.config.regularization_c,
            #     max_iter=10000,
            #     tol=1e-4,
            #     random_state=self.config.random_state
            # )
            model = create_l1_logistic_regression(
                regularization_c=(
                    self.config.regularization_c
                ),
                random_state=(
                    self.config.random_state
                )
            )

            model.fit(scaled, target)

            scores = np.abs(model.coef_[0])

            mask = (
                self._top_k(scores)
                & (scores > 1e-6)
            )

        elif method == SelectionMethod.RANDOM_FOREST:

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=self.config.random_state,
                n_jobs=1
            )

            model.fit(values, target)

            scores = model.feature_importances_

            mask = self._top_k(scores)

        else:

            raise ValueError(
                f"Unsupported method: {method}"
            )

        if not mask.any():
            raise ValueError(
                "No features survived selection"
            )

        self._input_columns = X.columns.tolist()

        self._selected = X.columns[
            mask
        ].tolist()

        self._report = pd.DataFrame({
            "feature": X.columns,
            "method": method.value,
            "score": scores,
            "selected": mask
        })

        return self

    def _require_fitted(self) -> None:

        if self._selected is None:
            raise RuntimeError(
                "FeatureSelector must be fitted first"
            )

    @property
    def selected_features(self) -> list[str]:

        self._require_fitted()

        return self._selected.copy()

    @property
    def removed_features(self) -> list[str]:

        self._require_fitted()

        return [
            column
            for column in self._input_columns
            if column not in self._selected
        ]

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        validate_numeric_frame(X)

        if set(X.columns) != set(self._input_columns):

            raise ValueError(
                "Input schema differs from fitted schema"
            )

        # Preserve fitted feature ordering.
        return X[self._selected].copy()

    def fit_transform(
        self,
        X: pd.DataFrame,
        y=None
    ) -> pd.DataFrame:

        return self.fit(X, y).transform(X)

    def report(self) -> pd.DataFrame:

        self._require_fitted()

        return self._report.copy(deep=True)