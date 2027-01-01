from math import comb

import numpy as np
import pandas as pd

from sklearn.preprocessing import PolynomialFeatures

from navy_ai.regression_models import (
    RegressionConfig,
    RegressionMethod,
    RegressionTrainingResult
)

from navy_ai.regression_metrics import (
    RegressionMetricsEngine
)

from navy_ai.optimization_engine import (
    OptimizationEngine
)

from navy_ai.optimization_models import (
    OptimizationConfig,
    OptimizerType,
    ObjectiveType,
    StopReason
)


class LinearRegressionEngine:

    def __init__(
        self,
        config: RegressionConfig | None = None
    ):

        self.config = config or RegressionConfig()

        self._reset()

    def _reset(self):

        self._fitted = False

        self._input_features = []

        self._expanded_features = []

        self._polynomial = None

        self._mean = None

        self._scale = None

        self._weights = None

        self._bias = None

        self._training_result = None

    def _require_fitted(self):

        if not self._fitted:

            raise RuntimeError(
                "Regression model has not been fitted"
            )

    @staticmethod
    def _validate_features(X):

        if isinstance(X, pd.DataFrame):

            if not X.columns.is_unique:

                raise ValueError(
                    "Duplicate feature names"
                )

            if not all(
                isinstance(c, str)
                for c in X.columns
            ):

                raise ValueError(
                    "Feature names must be strings"
                )

            names = X.columns.tolist()

            values = X.to_numpy(
                dtype=np.float64
            )

        else:

            values = np.asarray(
                X,
                dtype=np.float64
            )

            names = (
                [
                    f"x{i}"
                    for i in range(values.shape[1])
                ]
                if values.ndim == 2
                else []
            )

        if values.ndim != 2:

            raise ValueError(
                "Features must be two-dimensional"
            )

        if (
            values.shape[0] == 0
            or values.shape[1] == 0
        ):

            raise ValueError(
                "Empty feature matrix"
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Features must contain finite values"
            )

        return values, names

    @staticmethod
    def _validate_target(y, sample_count):

        values = np.asarray(
            y,
            dtype=np.float64
        )

        if values.shape != (sample_count,):

            raise ValueError(
                "Invalid target dimensions"
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Target must contain finite values"
            )

        return values

    def _fit_transform_features(
        self,
        values,
        names
    ):

        degree = self.config.polynomial_degree

        expanded_count = (
            comb(
                values.shape[1] + degree,
                degree
            ) - 1
        )

        if expanded_count > (
            self.config.max_expanded_features
        ):

            raise ValueError(
                "Polynomial expansion exceeds feature limit"
            )

        self._polynomial = PolynomialFeatures(
            degree=degree,
            include_bias=False
        )

        expanded = self._polynomial.fit_transform(
            values
        )

        self._expanded_features = (
            self._polynomial
            .get_feature_names_out(names)
            .tolist()
        )

        if self.config.standardize:

            self._mean = expanded.mean(axis=0)

            self._scale = expanded.std(axis=0)

            self._scale = np.where(
                self._scale == 0,
                1.0,
                self._scale
            )

        else:

            self._mean = np.zeros(
                expanded.shape[1]
            )

            self._scale = np.ones(
                expanded.shape[1]
            )

        transformed = (
            expanded - self._mean
        ) / self._scale

        if not np.isfinite(transformed).all():

            raise FloatingPointError(
                "Invalid transformed features"
            )

        return transformed

    def _transform_features(self, X):

        self._require_fitted()

        values, names = self._validate_features(X)

        if isinstance(X, pd.DataFrame):

            if set(names) != set(
                self._input_features
            ):

                raise ValueError(
                    "Prediction feature schema mismatch"
                )

            values = X[
                self._input_features
            ].to_numpy(dtype=np.float64)

        elif values.shape[1] != len(
            self._input_features
        ):

            raise ValueError(
                "Prediction feature count mismatch"
            )

        expanded = self._polynomial.transform(
            values
        )

        transformed = (
            expanded - self._mean
        ) / self._scale

        if not np.isfinite(transformed).all():

            raise FloatingPointError(
                "Invalid transformed features"
            )

        return transformed

    @staticmethod
    def _soft_threshold(value, threshold):

        return np.sign(value) * max(
            abs(value) - threshold,
            0.0
        )

    def _regularization_parameters(self):

        method = self.config.method

        alpha = self.config.alpha

        if method == RegressionMethod.RIDGE:

            return 0.0, alpha

        if method == RegressionMethod.LASSO:

            return alpha, 0.0

        if method == RegressionMethod.ELASTIC_NET:

            ratio = self.config.l1_ratio

            return (
                alpha * ratio,
                alpha * (1 - ratio)
            )

        return 0.0, 0.0

    def _coordinate_descent(
        self,
        X,
        y,
        l1,
        l2
    ):

        n, p = X.shape

        weights = np.zeros(p)

        residual = y.copy()

        denominators = (
            np.sum(X ** 2, axis=0) / n
            + l2
        )

        converged = False

        for iteration in range(
            1,
            self.config.max_iterations + 1
        ):

            previous = weights.copy()

            for j in range(p):

                column = X[:, j]

                residual += column * weights[j]

                rho = np.dot(
                    column,
                    residual
                ) / n

                if denominators[j] > 0:

                    weights[j] = (
                        self._soft_threshold(rho, l1)
                        / denominators[j]
                    )

                else:

                    weights[j] = 0.0

                residual -= column * weights[j]

            maximum_change = np.max(
                np.abs(weights - previous)
            )

            # Check first-order optimality conditions.
            gradient = (
                -(X.T @ residual) / n
                + l2 * weights
            )

            violations = np.where(
                weights != 0,
                np.abs(
                    gradient
                    + l1 * np.sign(weights)
                ),
                np.maximum(
                    np.abs(gradient) - l1,
                    0
                )
            )

            if (
                maximum_change <= self.config.tolerance
                and np.max(violations)
                <= self.config.tolerance
            ):

                converged = True

                break

        return weights, iteration, converged

    def _objective(self, X, y, weights, bias):

        residual = y - (X @ weights + bias)

        l1, l2 = self._regularization_parameters()

        return float(
            0.5 * np.mean(residual ** 2)
            + l1 * np.sum(np.abs(weights))
            + 0.5 * l2 * np.sum(weights ** 2)
        )

    def fit(self, X, y):

        self._reset()

        if (
            isinstance(X, pd.DataFrame)
            and isinstance(y, pd.Series)
            and not X.index.equals(y.index)
        ):

            raise ValueError(
                "Feature and target indexes differ"
            )

        values, names = self._validate_features(X)

        target = self._validate_target(
            y,
            len(values)
        )

        if len(values) < 2:

            raise ValueError(
                "At least two samples are required"
            )

        self._input_features = names.copy()

        transformed = self._fit_transform_features(
            values,
            names
        )

        X_mean = transformed.mean(axis=0)

        y_mean = target.mean()

        Xc = transformed - X_mean

        yc = target - y_mean

        n, p = Xc.shape

        method = self.config.method

        iterations = 1

        converged = True

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise"
        ):

            if method == RegressionMethod.OLS:

                weights = np.linalg.lstsq(
                    Xc,
                    yc,
                    rcond=None
                )[0]

            elif method == RegressionMethod.PSEUDOINVERSE:

                weights = np.linalg.pinv(Xc) @ yc

            elif method == RegressionMethod.RIDGE:

                alpha = self.config.alpha

                if alpha == 0:

                    weights = np.linalg.lstsq(
                        Xc,
                        yc,
                        rcond=None
                    )[0]

                else:

                    # Augmented least-squares solution.
                    augmented_X = np.vstack([
                        Xc,
                        np.sqrt(n * alpha) * np.eye(p)
                    ])

                    augmented_y = np.concatenate([
                        yc,
                        np.zeros(p)
                    ])

                    weights = np.linalg.lstsq(
                        augmented_X,
                        augmented_y,
                        rcond=None
                    )[0]

            elif method in (
                RegressionMethod.LASSO,
                RegressionMethod.ELASTIC_NET
            ):

                l1, l2 = (
                    self._regularization_parameters()
                )

                if l1 == 0 and l2 == 0:

                    weights = np.linalg.lstsq(
                        Xc,
                        yc,
                        rcond=None
                    )[0]

                else:

                    (
                        weights,
                        iterations,
                        converged
                    ) = self._coordinate_descent(
                        Xc,
                        yc,
                        l1,
                        l2
                    )

            elif method == RegressionMethod.GRADIENT_DESCENT:

                optimizer = OptimizationEngine(
                    OptimizationConfig(
                        optimizer=(
                            OptimizerType.GRADIENT_DESCENT
                        ),
                        objective=ObjectiveType.MSE,
                        learning_rate=(
                            self.config.learning_rate
                        ),
                        epochs=(
                            self.config.max_iterations
                        ),
                        batch_size=None,
                        gradient_tolerance=(
                            self.config.tolerance
                        ),
                        restore_best_weights=False,
                        shuffle=False,
                        random_state=(
                            self.config.random_state
                        )
                    )
                )

                result = optimizer.fit(
                    Xc,
                    yc
                )

                weights = np.asarray(
                    result.weights
                )

                iterations = result.epochs_completed

                converged = (
                    result.stop_reason
                    == StopReason.CONVERGED
                )

            else:

                raise ValueError(
                    f"Unsupported regression method: {method}"
                )

            bias = float(
                y_mean - X_mean @ weights
            )

            objective = self._objective(
                transformed,
                target,
                weights,
                bias
            )

        if not np.isfinite(weights).all():

            raise FloatingPointError(
                "Non-finite model weights"
            )

        if not np.isfinite(bias):

            raise FloatingPointError(
                "Non-finite model bias"
            )

        if not np.isfinite(objective):

            raise FloatingPointError(
                "Non-finite objective"
            )

        self._weights = weights.copy()

        self._bias = bias

        self._training_result = (
            RegressionTrainingResult(
                method=method,
                sample_count=n,
                feature_count=p,
                matrix_rank=int(
                    np.linalg.matrix_rank(Xc)
                ),
                iterations=iterations,
                converged=converged,
                objective_value=objective
            )
        )

        self._fitted = True

        return self

    def predict(self, X):

        transformed = self._transform_features(X)

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            predictions = (
                transformed @ self._weights
                + self._bias
            )

        if not np.isfinite(predictions).all():

            raise FloatingPointError(
                "Non-finite predictions"
            )

        return predictions

    def evaluate(self, X, y):

        if (
            isinstance(X, pd.DataFrame)
            and isinstance(y, pd.Series)
            and not X.index.equals(y.index)
        ):

            raise ValueError(
                "Feature and target indexes differ"
            )

        return RegressionMetricsEngine.evaluate(
            y,
            self.predict(X),
            len(self._expanded_features)
        )

    @property
    def coefficients(self):

        self._require_fitted()

        return (
            self._weights / self._scale
        ).copy()

    @property
    def intercept(self):

        self._require_fitted()

        return float(
            self._bias
            - self._mean @ self.coefficients
        )

    @property
    def feature_names(self):

        self._require_fitted()

        return self._expanded_features.copy()

    @property
    def training_result(self):

        self._require_fitted()

        return self._training_result

    def coefficient_report(self):

        self._require_fitted()

        return pd.DataFrame({
            "feature": self.feature_names,

            "model_coefficient": (
                self._weights.copy()
            ),

            "original_scale_coefficient": (
                self.coefficients
            ),

            "absolute_model_coefficient": (
                np.abs(self._weights)
            )
        })

    def residual_report(self, X, y):

        if (
            isinstance(X, pd.DataFrame)
            and isinstance(y, pd.Series)
            and not X.index.equals(y.index)
        ):

            raise ValueError(
                "Feature and target indexes differ"
            )

        predictions = self.predict(X)

        actual, predictions = (
            RegressionMetricsEngine.validate(
                y,
                predictions
            )
        )

        residuals = actual - predictions

        index = (
            X.index
            if isinstance(X, pd.DataFrame)
            else None
        )

        return pd.DataFrame({
            "actual": actual,

            "predicted": predictions,

            "residual": residuals,

            "absolute_error": np.abs(residuals),

            "squared_error": residuals ** 2

        }, index=index)