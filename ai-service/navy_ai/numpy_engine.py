import numpy as np

from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def create_vector(
    values: ArrayLike
) -> FloatArray:

    vector = np.asarray(
        values,
        dtype=np.float64
    )

    if vector.ndim != 1:
        raise ValueError(
            "Expected a one-dimensional vector"
        )

    if vector.size == 0:
        raise ValueError(
            "Vector cannot be empty"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Vector contains non-finite values"
        )

    return vector


def create_matrix(
    values: ArrayLike
) -> FloatArray:

    matrix = np.asarray(
        values,
        dtype=np.float64
    )

    if matrix.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional matrix"
        )

    if matrix.size == 0:
        raise ValueError(
            "Matrix cannot be empty"
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Matrix contains non-finite values"
        )

    return matrix


def add_vectors(
    first: ArrayLike,
    second: ArrayLike
) -> FloatArray:

    a = create_vector(first)
    b = create_vector(second)

    if a.shape != b.shape:
        raise ValueError(
            "Vector dimensions must match"
        )

    return np.add(a, b)


def dot_product(
    first: ArrayLike,
    second: ArrayLike
) -> float:

    a = create_vector(first)
    b = create_vector(second)

    if a.shape != b.shape:
        raise ValueError(
            "Vector dimensions must match"
        )

    return float(np.dot(a, b))


def multiply_matrices(
    first: ArrayLike,
    second: ArrayLike
) -> FloatArray:

    a = create_matrix(first)
    b = create_matrix(second)

    if a.shape[1] != b.shape[0]:
        raise ValueError(
            "Incompatible matrix dimensions"
        )

    return np.matmul(a, b)


def summarize(
    values: ArrayLike
) -> dict[str, float | int]:

    vector = create_vector(values)

    return {
        "count": int(vector.size),
        "minimum": float(np.min(vector)),
        "maximum": float(np.max(vector)),
        "mean": float(np.mean(vector)),
        "median": float(np.median(vector)),
        "variance": float(np.var(vector)),
        "std": float(np.std(vector))
    }