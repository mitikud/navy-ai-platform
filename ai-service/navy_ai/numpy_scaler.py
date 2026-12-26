import numpy as np

from numpy.typing import ArrayLike

from navy_ai.numpy_engine import (
    FloatArray,
    create_matrix
)


class NumPyStandardScaler:

    def __init__(self) -> None:

        self._mean: FloatArray | None = None

        self._scale: FloatArray | None = None

    def fit(
        self,
        dataset: ArrayLike
    ) -> "NumPyStandardScaler":

        matrix = create_matrix(dataset)

        mean = matrix.mean(axis=0)

        std = matrix.std(axis=0)

        scale = np.where(
            std == 0,
            1.0,
            std
        )

        if not np.all(np.isfinite(mean)):
            raise ValueError("Invalid feature means")

        if not np.all(np.isfinite(scale)):
            raise ValueError("Invalid feature scales")

        self._mean = mean

        self._scale = scale

        return self

    def _parameters(
        self
    ) -> tuple[FloatArray, FloatArray]:

        if self._mean is None or self._scale is None:

            raise RuntimeError(
                "Scaler has not been fitted"
            )

        return self._mean, self._scale

    def transform(
        self,
        dataset: ArrayLike
    ) -> FloatArray:

        mean, scale = self._parameters()

        matrix = create_matrix(dataset)

        if matrix.shape[1] != mean.size:

            raise ValueError(
                "Feature count does not match fitted data"
            )

        return (matrix - mean) / scale

    def fit_transform(
        self,
        dataset: ArrayLike
    ) -> FloatArray:

        return self.fit(dataset).transform(dataset)

    def inverse_transform(
        self,
        dataset: ArrayLike
    ) -> FloatArray:

        mean, scale = self._parameters()

        matrix = create_matrix(dataset)

        if matrix.shape[1] != mean.size:

            raise ValueError(
                "Feature count does not match fitted data"
            )

        return matrix * scale + mean

    @property
    def mean_(self) -> FloatArray:

        mean, _ = self._parameters()

        return mean.copy()

    @property
    def scale_(self) -> FloatArray:

        _, scale = self._parameters()

        return scale.copy()