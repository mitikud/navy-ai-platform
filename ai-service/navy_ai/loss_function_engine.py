import numpy as np

from navy_ai.loss_models import (
    LossType,
    LossConfig,
    LossReport
)


class LossFunctionEngine:

    def __init__(
        self,
        config: LossConfig
    ):

        self.config = config

    @staticmethod
    def _array(values, name):

        raw = np.asarray(values)

        if np.iscomplexobj(raw):
            raise ValueError(
                f"{name} must be real-valued"
            )

        array = np.asarray(
            values,
            dtype=np.float64
        )

        if array.size == 0:
            raise ValueError(
                f"{name} cannot be empty"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} must be finite"
            )

        return array

    @classmethod
    def _validate_pair(
        cls,
        y_true,
        y_pred
    ):

        actual = cls._array(
            y_true,
            "Actual values"
        )

        predicted = cls._array(
            y_pred,
            "Predicted values"
        )

        if (
            actual.ndim != 1
            or predicted.ndim != 1
        ):
            raise ValueError(
                "Expected one-dimensional vectors"
            )

        if actual.shape != predicted.shape:
            raise ValueError(
                "Actual and predicted shapes differ"
            )

        return actual, predicted

    @staticmethod
    def _safe_mean(losses):

        result = float(np.mean(losses))

        if not np.isfinite(result):
            raise ValueError(
                "Calculated loss is not finite"
            )

        return result

    @classmethod
    def mae(cls, y_true, y_pred):

        actual, predicted = cls._validate_pair(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            losses = np.abs(
                actual - predicted
            )

            return cls._safe_mean(losses)

    @classmethod
    def mse(cls, y_true, y_pred):

        actual, predicted = cls._validate_pair(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            losses = (
                actual - predicted
            ) ** 2

            return cls._safe_mean(losses)

    @classmethod
    def rmse(cls, y_true, y_pred):

        return float(
            np.sqrt(
                cls.mse(y_true, y_pred)
            )
        )

    @classmethod
    def huber(
        cls,
        y_true,
        y_pred,
        delta=1.0
    ):

        if (
            not np.isfinite(delta)
            or delta <= 0
        ):
            raise ValueError(
                "Delta must be finite and positive"
            )

        actual, predicted = cls._validate_pair(
            y_true,
            y_pred
        )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            error = np.abs(
                actual - predicted
            )

            quadratic = np.minimum(
                error,
                delta
            )

            linear = error - quadratic

            losses = (
                0.5 * quadratic ** 2
                + delta * linear
            )

            return cls._safe_mean(losses)

    @staticmethod
    def _validate_binary_labels(actual):

        if not np.isin(
            actual,
            [0, 1]
        ).all():

            raise ValueError(
                "Binary labels must be 0 or 1"
            )

    @staticmethod
    def _validate_epsilon(epsilon):

        if not (
            np.isfinite(epsilon)
            and 1e-15 <= epsilon < 0.5
        ):

            raise ValueError(
                "Invalid probability clipping epsilon"
            )

    @classmethod
    def binary_cross_entropy(
        cls,
        y_true,
        y_pred,
        epsilon=1e-15
    ):

        cls._validate_epsilon(epsilon)

        actual, predicted = cls._validate_pair(
            y_true,
            y_pred
        )

        cls._validate_binary_labels(actual)

        if (
            (predicted < 0).any()
            or (predicted > 1).any()
        ):
            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        predicted = np.clip(
            predicted,
            epsilon,
            1.0 - epsilon
        )

        losses = -(
            actual * np.log(predicted)
            + (1.0 - actual)
            * np.log1p(-predicted)
        )

        return cls._safe_mean(losses)

    @classmethod
    def binary_cross_entropy_from_logits(
        cls,
        y_true,
        logits
    ):

        actual, logits = cls._validate_pair(
            y_true,
            logits
        )

        cls._validate_binary_labels(actual)

        # Stable softplus implementation.
        # Avoid cancellation for confident predictions.
        signed_logits = np.where(
            actual == 1,
            -logits,
            logits
        )

        losses = np.logaddexp(
            0.0,
            signed_logits
        )

        return cls._safe_mean(losses)

    @classmethod
    def _validate_multiclass(
        cls,
        y_true,
        predictions
    ):

        actual = cls._array(
            y_true,
            "Class labels"
        )

        predicted = cls._array(
            predictions,
            "Predictions"
        )

        if actual.ndim != 1:
            raise ValueError(
                "Expected integer class label vector"
            )

        if predicted.ndim != 2:
            raise ValueError(
                "Expected a prediction matrix"
            )

        if predicted.shape[1] < 2:
            raise ValueError(
                "At least two classes are required"
            )

        if len(actual) != len(predicted):
            raise ValueError(
                "Sample count mismatch"
            )

        if not np.equal(
            actual,
            np.floor(actual)
        ).all():

            raise ValueError(
                "Class labels must be integers"
            )

        if (
            (actual < 0).any()
            or (actual >= predicted.shape[1]).any()
        ):
            raise ValueError(
                "Class label out of range"
            )

        return actual.astype(np.int64), predicted

    @classmethod
    def categorical_cross_entropy(
        cls,
        y_true,
        probabilities,
        epsilon=1e-15
    ):

        cls._validate_epsilon(epsilon)

        actual, probabilities = (
            cls._validate_multiclass(
                y_true,
                probabilities
            )
        )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Invalid class probabilities"
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            rtol=0.0,
            atol=1e-8
        ):
            raise ValueError(
                "Class probabilities must sum to one"
            )

        correct_probabilities = probabilities[
            np.arange(len(actual)),
            actual
        ]

        correct_probabilities = np.clip(
            correct_probabilities,
            epsilon,
            1.0
        )

        losses = -np.log(
            correct_probabilities
        )

        return cls._safe_mean(losses)

    @classmethod
    def categorical_cross_entropy_from_logits(
        cls,
        y_true,
        logits
    ):

        actual, logits = (
            cls._validate_multiclass(
                y_true,
                logits
            )
        )

        # Stable log-sum-exp.
        with np.errstate(over="ignore"):

            shifted = logits - np.max(
                logits,
                axis=1,
                keepdims=True
            )

        log_sum_exp = np.log(
            np.exp(shifted).sum(axis=1)
        )

        correct_logits = shifted[
            np.arange(len(actual)),
            actual
        ]

        losses = (
            log_sum_exp - correct_logits
        )

        return cls._safe_mean(losses)

    def evaluate(
        self,
        y_true,
        predictions
    ) -> LossReport:

        method = self.config.loss_type

        if method == LossType.MAE:

            loss = self.mae(
                y_true,
                predictions
            )

        elif method == LossType.MSE:

            loss = self.mse(
                y_true,
                predictions
            )

        elif method == LossType.RMSE:

            loss = self.rmse(
                y_true,
                predictions
            )

        elif method == LossType.HUBER:

            loss = self.huber(
                y_true,
                predictions,
                delta=self.config.delta
            )

        elif method == LossType.BINARY_CROSS_ENTROPY:

            loss = self.binary_cross_entropy(
                y_true,
                predictions,
                epsilon=self.config.epsilon
            )

        elif method == (
            LossType.BINARY_CROSS_ENTROPY_LOGITS
        ):

            loss = (
                self.binary_cross_entropy_from_logits(
                    y_true,
                    predictions
                )
            )

        elif method == (
            LossType.CATEGORICAL_CROSS_ENTROPY
        ):

            loss = self.categorical_cross_entropy(
                y_true,
                predictions,
                epsilon=self.config.epsilon
            )

        elif method == (
            LossType.CATEGORICAL_CROSS_ENTROPY_LOGITS
        ):

            loss = (
                self.categorical_cross_entropy_from_logits(
                    y_true,
                    predictions
                )
            )

        else:

            raise ValueError(
                f"Unsupported loss type: {method}"
            )

        return LossReport(
            loss_type=method,
            sample_count=len(y_true),
            loss=loss
        )