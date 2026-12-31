import numpy as np


class HypothesisEngine:

    @staticmethod
    def _validate_array(
        values,
        name: str
    ) -> np.ndarray:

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
                f"{name} must contain finite values"
            )

        return array

    @classmethod
    def linear(
        cls,
        X,
        weights,
        bias=0.0
    ) -> np.ndarray:

        X = cls._validate_array(
            X,
            "Features"
        )

        weights = cls._validate_array(
            weights,
            "Weights"
        )

        bias = cls._validate_array(
            bias,
            "Bias"
        )

        if X.ndim != 2:
            raise ValueError(
                "Features must be two-dimensional"
            )

        if weights.ndim not in (1, 2):
            raise ValueError(
                "Weights must be a vector or matrix"
            )

        if X.shape[1] != weights.shape[0]:
            raise ValueError(
                "Feature and weight dimensions differ"
            )

        if weights.ndim == 1:

            if bias.ndim != 0:
                raise ValueError(
                    "Single-output bias must be scalar"
                )

        else:

            output_count = weights.shape[1]

            if (
                bias.ndim != 0
                and bias.shape != (output_count,)
            ):
                raise ValueError(
                    "Invalid output bias dimensions"
                )

        with np.errstate(
            over="raise",
            invalid="raise"
        ):

            result = X @ weights + bias

        if not np.isfinite(result).all():
            raise ValueError(
                "Linear output is not finite"
            )

        return result

    @classmethod
    def sigmoid(cls, logits):

        z = cls._validate_array(
            logits,
            "Logits"
        )

        result = np.empty_like(z)

        positive = z >= 0

        result[positive] = (
            1.0
            / (1.0 + np.exp(-z[positive]))
        )

        exp_z = np.exp(z[~positive])

        result[~positive] = (
            exp_z / (1.0 + exp_z)
        )

        return result

    @classmethod
    def softmax(cls, logits):

        z = cls._validate_array(
            logits,
            "Logits"
        )

        if z.ndim != 2:
            raise ValueError(
                "Softmax requires a two-dimensional matrix"
            )

        if z.shape[1] < 2:
            raise ValueError(
                "Softmax requires at least two classes"
            )

        with np.errstate(over="ignore"):

            shifted = z - np.max(
                z,
                axis=1,
                keepdims=True
            )

        exponentials = np.exp(shifted)

        return exponentials / np.sum(
            exponentials,
            axis=1,
            keepdims=True
        )

    @classmethod
    def binary_probabilities(
        cls,
        X,
        weights,
        bias=0.0
    ):

        logits = cls.linear(
            X,
            weights,
            bias
        )

        if logits.ndim != 1:
            raise ValueError(
                "Binary classification requires "
                "one logit per observation"
            )

        return cls.sigmoid(logits)

    @classmethod
    def multiclass_probabilities(
        cls,
        X,
        weights,
        bias=0.0
    ):

        logits = cls.linear(
            X,
            weights,
            bias
        )

        return cls.softmax(logits)