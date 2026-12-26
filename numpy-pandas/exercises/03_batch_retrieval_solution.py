import numpy as np

from navy_ai.vectorized_engine import (
    cosine_similarity_matrix
)


def main() -> None:

    titles = np.array([
        "Personal Loan Policy",
        "Mortgage Policy",
        "Card Replacement Policy",
        "Fraud Reporting Policy"
    ])

    documents = np.array([
        [0.9, 0.2, 0.1],
        [0.8, 0.3, 0.1],
        [0.2, 0.9, 0.1],
        [0.1, 0.2, 0.9]
    ])

    queries = np.array([
        [0.95, 0.15, 0.1],
        [0.1, 0.2, 0.95]
    ])

    questions = [
        "How do I apply for a loan?",
        "How do I report fraud?"
    ]

    similarities = cosine_similarity_matrix(
        queries,
        documents
    )

    top_k = 2

    threshold = 0.5

    # Sort scores from highest to lowest
    ranked_indices = np.argsort(
        -similarities,
        axis=1,
        kind="stable"
    )

    top_indices = ranked_indices[:, :top_k]

    for query_index, indices in enumerate(top_indices):

        print(f"\nQuestion: {questions[query_index]}")

        rank = 1

        for document_index in indices:

            score = similarities[
                query_index,
                document_index
            ]

            if score < threshold:
                continue

            print(
                f"{rank}. {titles[document_index]} "
                f"Score: {score:.4f}"
            )

            rank += 1

        if rank == 1:
            print("No relevant documents found")


if __name__ == "__main__":
    main()