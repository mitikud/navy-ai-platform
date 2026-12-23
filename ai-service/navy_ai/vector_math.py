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