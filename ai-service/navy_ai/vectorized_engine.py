import numpy as np

from numpy.typing import ArrayLike

from navy_ai.numpy_engine import (
    FloatArray,
    create_matrix,
    create_vector
)


def normalize_embeddings(
    embeddings: ArrayLike
) -> FloatArray:

    matrix = create_matrix(embeddings)

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError(
            "Zero embeddings cannot be normalized"
        )

    return matrix / norms


def cosine_similarity_matrix(
    queries: ArrayLike,
    documents: ArrayLike
) -> FloatArray:

    query_matrix = normalize_embeddings(queries)

    document_matrix = normalize_embeddings(documents)

    if query_matrix.shape[1] != document_matrix.shape[1]:
        raise ValueError(
            "Embedding dimensions must match"
        )

    similarities = (
        query_matrix @ document_matrix.T
    )

    return np.clip(similarities, -1.0, 1.0)


def relu(values: ArrayLike) -> FloatArray:

    array = np.asarray(
        values,
        dtype=np.float64
    )

    return np.maximum(0, array)


def sigmoid(values: ArrayLike) -> FloatArray:

    array = np.asarray(
        values,
        dtype=np.float64
    )

    return np.exp(
        -np.logaddexp(0, -array)
    )


def softmax(logits: ArrayLike) -> FloatArray:

    matrix = create_matrix(logits)

    shifted = matrix - np.max(
        matrix,
        axis=1,
        keepdims=True
    )

    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=1,
        keepdims=True
    )


def dense_forward(
    inputs: ArrayLike,
    weights: ArrayLike,
    biases: ArrayLike,
    activation: str = "relu"
) -> FloatArray:

    X = create_matrix(inputs)
    W = create_matrix(weights)
    b = create_vector(biases)

    if X.shape[1] != W.shape[0]:
        raise ValueError(
            "Input and weight dimensions must match"
        )

    if b.size != W.shape[1]:
        raise ValueError(
            "Bias count must match neuron count"
        )

    Z = X @ W + b

    match activation:

        case "relu":
            return relu(Z)

        case "sigmoid":
            return sigmoid(Z)

        case "softmax":
            return softmax(Z)

        case "linear":
            return Z

        case _:
            raise ValueError(
                f"Unsupported activation: {activation}"
            )


def fit_linear_regression(
    features: ArrayLike,
    targets: ArrayLike
) -> tuple[FloatArray, float]:

    X = create_matrix(features)
    y = create_vector(targets)

    if X.shape[0] != y.size:
        raise ValueError(
            "Feature and target counts must match"
        )

    # Add a column for the intercept
    design_matrix = np.column_stack((
        np.ones(X.shape[0]),
        X
    ))

    coefficients, _, _, _ = np.linalg.lstsq(
        design_matrix,
        y,
        rcond=None
    )

    intercept = float(coefficients[0])

    weights = coefficients[1:]

    return weights, intercept


def predict_linear_regression(
    features: ArrayLike,
    weights: ArrayLike,
    intercept: float
) -> FloatArray:

    X = create_matrix(features)
    W = create_vector(weights)

    if X.shape[1] != W.size:
        raise ValueError(
            "Feature and weight dimensions must match"
        )

    if not np.isfinite(intercept):
        raise ValueError(
            "Intercept must be finite"
        )

    return X @ W + intercept