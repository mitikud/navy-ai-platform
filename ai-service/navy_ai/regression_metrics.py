import numpy as np

from navy_ai.regression_models import (
    RegressionMetrics
)


class RegressionMetricsEngine:

    @staticmethod
    def validate(y_true, y_pred):

        actual = np.asarray(
            y_true,
            dtype=np.float64
        )

        predicted = np.asarray(
            y_pred,
            dtype=np.float64
        )

        if actual.ndim != 1:

            raise ValueError(
                "Actual values must be one-dimensional"
            )

        if predicted.ndim != 1:

            raise ValueError(
                "Predictions must be one-dimensional"
            )

        if actual.shape != predicted.shape:

            raise ValueError(
                "Prediction shape mismatch"
            )

        if actual.size == 0:

            raise ValueError(
                "Empty evaluation dataset"
            )

        if not np.isfinite(actual).all():

            raise ValueError(
                "Invalid actual values"
            )

        if not np.isfinite(predicted).all():

            raise ValueError(
                "Invalid predicted values"
            )

        return actual, predicted

    @classmethod
    def residuals(cls, y_true, y_pred):

        actual, predicted = cls.validate(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            return actual - predicted

    @classmethod
    def mae(cls, y_true, y_pred):

        residuals = cls.residuals(
            y_true,
            y_pred
        )

        return float(
            np.mean(np.abs(residuals))
        )

    @classmethod
    def mse(cls, y_true, y_pred):

        residuals = cls.residuals(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            return float(
                np.mean(residuals ** 2)
            )

    @classmethod
    def rmse(cls, y_true, y_pred):

        return float(
            np.sqrt(cls.mse(y_true, y_pred))
        )

    @classmethod
    def r_squared(cls, y_true, y_pred):

        actual, predicted = cls.validate(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            ss_total = np.sum(
                (actual - actual.mean()) ** 2
            )

            ss_residual = np.sum(
                (actual - predicted) ** 2
            )

            if ss_total == 0:

                return None

            return float(
                1 - ss_residual / ss_total
            )

    @classmethod
    def evaluate(
        cls,
        y_true,
        y_pred,
        feature_count
    ):

        if feature_count < 0:

            raise ValueError(
                "Feature count cannot be negative"
            )

        actual, predicted = cls.validate(
            y_true,
            y_pred
        )

        n = len(actual)

        residuals = cls.residuals(
            actual,
            predicted
        )

        r2 = cls.r_squared(
            actual,
            predicted
        )

        adjusted = None

        if (
            r2 is not None
            and n > feature_count + 1
        ):

            adjusted = 1 - (
                (1 - r2)
                * (n - 1)
                / (n - feature_count - 1)
            )

        return RegressionMetrics(
            sample_count=n,
            feature_count=feature_count,
            mae=cls.mae(actual, predicted),
            mse=cls.mse(actual, predicted),
            rmse=cls.rmse(actual, predicted),
            r_squared=r2,
            adjusted_r_squared=adjusted,
            mean_residual=float(
                residuals.mean()
            ),
            residual_std=float(
                residuals.std()
            )
        )