
# 1. What is cosine similarity?
# Cosine similarity measures how closely two nonzero vectors point in the same direction, regardless of their magnitude.

# It calculates the cosine of the angle between two vectors.

# CosineSimilarity(A,B) = A.B / (||A|| *||B||)

# Symbol	Meaning
# A.B	Dot product
# ||A||	Magnitude of vector A
# ||B||	Magnitude of vector B
# theta	Angle between vectors
# theta = 1 = 0 degrees means the vectors point in the same direction, resulting in a cosine similarity of 1.
# theta = 0 = 90 degrees means the vectors are orthogonal, resulting in a cosine similarity of 0.
# theta = -1 = 180 degrees means the vectors point in opposite directions, resulting in a cosine similarity of -1.

# 5. Cosine distance
# Some vector databases return cosine distance instead of cosine similarity.

# A common definition is:
# CosineDistance = 1-CosineSimilarity

# Higher similarity is better. Lower distance is better.

import math


def cosine_similarity(
    a: list[float],
    b: list[float]
) -> float:

    if not a or not b or len(a) != len(b):
        raise ValueError("Invalid vector dimensions")

    # Step 1: Calculate dot product
    dot = sum(
        x * y
        for x, y in zip(a, b)
    )

    # Step 2: Calculate magnitude of A
    magnitude_a = math.sqrt(
        sum(x ** 2 for x in a)
    )

    # Step 3: Calculate magnitude of B
    magnitude_b = math.sqrt(
        sum(y ** 2 for y in b)
    )

    # Prevent division by zero
    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError(
            "Cosine similarity requires nonzero vectors"
        )

    # Step 4: Calculate similarity
    similarity = dot / (
        magnitude_a * magnitude_b
    )

    # Protect against small floating-point errors
    return max(-1.0, min(1.0, similarity))


if __name__ == "__main__":

    print(cosine_similarity(
        [1, 2, 3],
        [2, 4, 6]
    ))