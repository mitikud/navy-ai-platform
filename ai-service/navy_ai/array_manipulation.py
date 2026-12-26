import math

import numpy as np

from numpy.typing import ArrayLike

from navy_ai.numpy_engine import (
    FloatArray,
    create_matrix,
    create_vector
)


def filter_transactions(
    amounts: ArrayLike,
    minimum: float,
    maximum: float | None = None
) -> FloatArray:

    vector = create_vector(amounts)

    if not math.isfinite(minimum):
        raise ValueError(
            "Minimum must be finite"
        )

    if maximum is not None:

        if not math.isfinite(maximum):
            raise ValueError(
                "Maximum must be finite"
            )

        if maximum < minimum:
            raise ValueError(
                "Maximum cannot be less than minimum"
            )

    mask = vector >= minimum

    if maximum is not None:
        mask &= vector <= maximum

    return vector[mask]


def select_features(
    dataset: ArrayLike,
    feature_indices: list[int]
) -> FloatArray:

    matrix = create_matrix(dataset)

    if not feature_indices:
        raise ValueError(
            "At least one feature is required"
        )

    column_count = matrix.shape[1]

    if any(
        index < 0 or index >= column_count
        for index in feature_indices
    ):
        raise ValueError(
            "Invalid feature index"
        )

    return matrix[:, feature_indices]


def filter_rows(
    dataset: ArrayLike,
    feature_index: int,
    minimum: float
) -> FloatArray:

    matrix = create_matrix(dataset)

    if not math.isfinite(minimum):
        raise ValueError(
            "Minimum must be finite"
        )

    if not 0 <= feature_index < matrix.shape[1]:
        raise ValueError(
            "Invalid feature index"
        )

    mask = matrix[:, feature_index] >= minimum

    return matrix[mask]


def combine_datasets(
    datasets: list[ArrayLike]
) -> FloatArray:

    if not datasets:
        raise ValueError(
            "At least one dataset is required"
        )

    matrices = [
        create_matrix(dataset)
        for dataset in datasets
    ]

    expected_columns = matrices[0].shape[1]

    if any(
        matrix.shape[1] != expected_columns
        for matrix in matrices
    ):
        raise ValueError(
            "Datasets must have equal feature counts"
        )

    return np.concatenate(
        matrices,
        axis=0
    )


def create_feature_matrix(
    features: list[ArrayLike]
) -> FloatArray:

    if not features:
        raise ValueError(
            "At least one feature is required"
        )

    vectors = [
        create_vector(feature)
        for feature in features
    ]

    expected_length = vectors[0].size

    if any(
        vector.size != expected_length
        for vector in vectors
    ):
        raise ValueError(
            "Features must have equal lengths"
        )

    return np.column_stack(vectors)


def create_batches(
    dataset: ArrayLike,
    batch_size: int
) -> list[FloatArray]:

    matrix = create_matrix(dataset)

    if batch_size <= 0:
        raise ValueError(
            "Batch size must be positive"
        )

    return [
        matrix[start:start + batch_size].copy()
        for start in range(
            0,
            matrix.shape[0],
            batch_size
        )
    ]


def reshape_dataset(
    dataset: ArrayLike,
    shape: tuple[int, ...]
) -> FloatArray:

    array = np.asarray(
        dataset,
        dtype=np.float64
    )

    if array.size == 0:
        raise ValueError(
            "Dataset cannot be empty"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Dataset contains non-finite values"
        )

    return array.reshape(shape).copy()


def flatten_dataset(
    dataset: ArrayLike
) -> FloatArray:

    matrix = create_matrix(dataset)

    return matrix.flatten()