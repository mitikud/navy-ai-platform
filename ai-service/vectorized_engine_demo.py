import numpy as np

from navy_ai.numpy_scaler import NumPyStandardScaler

from navy_ai.vectorized_engine import (
    cosine_similarity_matrix,
    dense_forward,
    fit_linear_regression,
    predict_linear_regression
)


def main() -> None:

    print("\n--- Feature standardization ---")

    training = np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780]
    ])

    test = np.array([
        [40, 85000, 750]
    ])

    scaler = NumPyStandardScaler()

    print("Training:")
    print(scaler.fit_transform(training))

    print("Test:")
    print(scaler.transform(test))

    print("\n--- Batch similarity search ---")

    queries = [
        [0.95, 0.15, 0.1],
        [0.1, 0.2, 0.95]
    ]

    documents = [
        [0.9, 0.2, 0.1],
        [0.8, 0.3, 0.1],
        [0.2, 0.9, 0.1],
        [0.1, 0.2, 0.9]
    ]

    titles = [
        "Personal Loan Policy",
        "Mortgage Policy",
        "Card Replacement Policy",
        "Fraud Reporting Policy"
    ]

    similarities = cosine_similarity_matrix(
        queries,
        documents
    )

    print("Similarity matrix:")
    print(similarities)

    best_matches = np.argmax(
        similarities,
        axis=1
    )

    for query_index, document_index in enumerate(
        best_matches
    ):

        print(
            f"Query {query_index + 1}: "
            f"{titles[document_index]}"
        )

    print("\n--- Neural network forward pass ---")

    output = dense_forward(
        inputs=[
            [0.8, 0.4, 0.6],
            [0.3, 0.9, 0.2]
        ],
        weights=[
            [0.5, 0.2],
            [-0.2, 0.7],
            [0.9, -0.3]
        ],
        biases=[0.1, 0.2],
        activation="sigmoid"
    )

    print(output)

    print("\n--- Linear regression ---")

    features = [
        [1],
        [2],
        [3],
        [4],
        [5]
    ]

    targets = [
        5, 8, 11, 14, 17
    ]

    weights, intercept = fit_linear_regression(
        features,
        targets
    )

    predictions = predict_linear_regression(
        [[6], [7]],
        weights,
        intercept
    )

    print("Weights:", weights)
    print("Intercept:", intercept)
    print("Predictions:", predictions)


if __name__ == "__main__":
    main()