import math


def validate_vectors(
    a: list[float],
    b: list[float]
) -> None:

    if not a or not b:
        raise ValueError("Vectors cannot be empty")

    if len(a) != len(b):
        raise ValueError(
            "Vectors must have equal dimensions"
        )
    if not all(math.isfinite(x) for x in a):
        raise ValueError(
            "Vector A contains non-finite values"
        )

    if not all(math.isfinite(x) for x in b):
        raise ValueError(
            "Vector B contains non-finite values"
        )


def add(
    a: list[float],
    b: list[float]
) -> list[float]:

    validate_vectors(a, b)

    return [
        x + y
        for x, y in zip(a, b)
    ]


def subtract(
    a: list[float],
    b: list[float]
) -> list[float]:

    validate_vectors(a, b)

    return [
        x - y
        for x, y in zip(a, b)
    ]


def scale(
    vector: list[float],
    scalar: float
) -> list[float]:

    return [
        value * scalar
        for value in vector
    ]


def dot_product(
    a: list[float],
    b: list[float]
) -> float:

    validate_vectors(a, b)

    return sum(
        x * y
        for x, y in zip(a, b)
    )


def magnitude(vector: list[float]) -> float:

    if not vector:
        raise ValueError("Vector cannot be empty")

    return math.sqrt(
        sum(value ** 2 for value in vector)
    )


def normalize(
    vector: list[float]
) -> list[float]:

    length = magnitude(vector)

    if length == 0:
        raise ValueError(
            "Cannot normalize a zero vector"
        )

    return [
        value / length
        for value in vector
    ]

def euclidean_distance(
    a: list[float],
    b: list[float]
) -> float:

    validate_vectors(a, b)

    return math.sqrt(
        sum(
            (x - y) ** 2
            for x, y in zip(a, b)
        )
    )


def manhattan_distance(
    a: list[float],
    b: list[float]
) -> float:

    validate_vectors(a, b)

    return sum(
        abs(x - y)
        for x, y in zip(a, b)
    )


def cosine_similarity(
    a: list[float],
    b: list[float]
) -> float:

    validate_vectors(a, b)

    magnitude_a = magnitude(a)

    magnitude_b = magnitude(b)

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError(
            "Cosine similarity requires nonzero vectors"
        )

    similarity = dot_product(a, b) / (
        magnitude_a * magnitude_b
    )

    return max(-1.0, min(1.0, similarity))


def cosine_distance(
    a: list[float],
    b: list[float]
) -> float:

    return 1.0 - cosine_similarity(a, b)