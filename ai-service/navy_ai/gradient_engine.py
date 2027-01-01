import numpy as np

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.optimization_models import (
    ObjectiveType
)


class GradientEngine:

    @staticmethod
    def validate_data(X, y):

        X = HypothesisEngine._validate_array(
            X, "Features"
        )

        y = HypothesisEngine._validate_array(
            y, "Targets"
        )

        if X.ndim != 2:

            raise ValueError(
                "Features must be two-dimensional"
            )

        if y.ndim != 1:

            raise ValueError(
                "Targets must be one-dimensional"
            )

        if X.shape[0] != y.shape[0]:

            raise ValueError(
                "Sample count mismatch"
            )

        return X, y

    @classmethod
    def mse_gradient(
        cls,
        X,
        y,
        weights,
        bias
    ):

        X, y = cls.validate_data(X, y)

        predictions = HypothesisEngine.linear(
            X, weights, bias
        )

        if predictions.shape != y.shape:

            raise ValueError(
                "Prediction shape mismatch"
            )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            residual = predictions - y

            dw = (
                2.0 * (X.T @ residual)
                / len(y)
            )

            db = 2.0 * np.mean(residual)

        return cls._validate_gradient(dw, db)

    @classmethod
    def binary_cross_entropy_gradient(
        cls,
        X,
        y,
        weights,
        bias
    ):

        X, y = cls.validate_data(X, y)

        if not np.isin(y, [0, 1]).all():

            raise ValueError(
                "Binary targets must be 0 or 1"
            )

        probabilities = (
            HypothesisEngine.binary_probabilities(
                X, weights, bias
            )
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            residual = probabilities - y

            dw = (
                X.T @ residual
            ) / len(y)

            db = np.mean(residual)

        return cls._validate_gradient(dw, db)

    @staticmethod
    def _validate_gradient(dw, db):

        if (
            not np.isfinite(dw).all()
            or not np.isfinite(db)
        ):

            raise FloatingPointError(
                "Non-finite gradient detected"
            )

        return dw, float(db)

    @classmethod
    def calculate(
        cls,
        objective,
        X,
        y,
        weights,
        bias
    ):

        if objective == ObjectiveType.MSE:

            return cls.mse_gradient(
                X, y, weights, bias
            )

        if objective == (
            ObjectiveType.BINARY_CROSS_ENTROPY
        ):

            return (
                cls.binary_cross_entropy_gradient(
                    X, y, weights, bias
                )
            )

        raise ValueError(
            f"Unsupported objective: {objective}"
        )

    @staticmethod
    def gradient_norm(gradient):

        gradient = HypothesisEngine._validate_array(
            gradient, "Gradient"
        )

        scale = np.max(np.abs(gradient))

        if scale == 0:

            return 0.0

        with np.errstate(over="raise"):

            norm = scale * np.linalg.norm(
                gradient / scale
            )

        if not np.isfinite(norm):

            raise FloatingPointError(
                "Non-finite gradient norm"
            )

        return float(norm)

    @classmethod
    def clip_gradient(
        cls,
        gradient,
        max_norm
    ):

        gradient = HypothesisEngine._validate_array(
            gradient, "Gradient"
        )

        if (
            not np.isfinite(max_norm)
            or max_norm <= 0
        ):

            raise ValueError(
                "Maximum norm must be finite and positive"
            )

        norm = cls.gradient_norm(gradient)

        if norm > max_norm:

            return gradient * (max_norm / norm)

        return gradient.copy()