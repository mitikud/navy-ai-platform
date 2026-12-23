# 1. What is a dot product?
# A dot product is a mathematical operation that takes two equal-length vectors and returns a single number.

# It is one of the most important mathematical operations in AI.

# Dot products are used in neural networks, semantic search, recommendation systems, transformers and attention mechanisms.
A=[2,3,4]
B=[1,5,2]

# A.B = 2*1 + 3*5 + 4*2 = 2 + 15 + 8 = 25

def dot_product(
    vector_a: list[float],
    vector_b: list[float]
) -> float:

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Vectors must have equal dimensions"
        )

    return sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )


if __name__ == "__main__":

    a = [2, 3, 4]

    b = [1, 5, 2]

    print(dot_product(a, b))

# Dot product in banking AI
# How can I apply for a personal loan?

query = [0.9, 0.2, 0.1]

documents = {
    "Loan Policy": [0.8, 0.3, 0.1],
    "Card Policy": [0.2, 0.8, 0.3],
    "Fraud Policy": [0.1, 0.2, 0.9]
}

for name, embedding in documents.items():

    score = dot_product(query, embedding)

    print(f"{name}: {score:.2f}")