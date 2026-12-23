# 1. What is Euclidean distance?
# Euclidean distance measures the straight-line distance between two points in a multidimensional space.

# Imagine two locations on a map. Euclidean distance measures the direct distance between them rather than the distance traveled along roads.

# In AI, those points can represent documents, images, customer features or embeddings.
# Euclidean distance is used in K-nearest neighbors, K-means clustering, image similarity, anomaly detection and vector search.
# d(A,B)=sqrt{(x2-x1)^2+(y2-y1)^2}

import math


def euclidean_distance(
    a: list[float],
    b: list[float]
) -> float:

    if not a or not b:
        raise ValueError("Vectors cannot be empty")

    if len(a) != len(b):
        raise ValueError(
            "Vectors must have equal dimensions"
        )

    # Calculate squared differences
    squared_differences = [
        (x - y) ** 2
        for x, y in zip(a, b)
    ]

    # Add squared differences
    total = sum(squared_differences)

    # Calculate square root
    return math.sqrt(total)


if __name__ == "__main__":

    a = [1, 2]
    b = [4, 6]

    print(euclidean_distance(a, b))

# Banking AI example
# Suppose we represent a banking query and three documents using simplified numerical vectors.

query = [0.9, 0.2, 0.1]

documents = {
    "Loan Policy": [0.8, 0.3, 0.1],
    "Card Policy": [0.2, 0.8, 0.3],
    "Fraud Policy": [0.1, 0.2, 0.9]
}

for name, vector in documents.items():

    distance = euclidean_distance(
        query,
        vector
    )

    print(f"{name}: {distance:.4f}")
