import logging

from navy_ai.retrieval_models import (
    VectorDocument,
    SimilarityMetric
)

from navy_ai.vector_store import (
    InMemoryVectorStore
)


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s %(message)s"
)


def main():

    store = InMemoryVectorStore(
        dimension=3
    )

    documents = [

        VectorDocument(
            document_id="DOC-001",
            title="Personal Loan Policy",
            content=(
                "Members may apply for personal "
                "loans online. Applications require "
                "identity verification."
            ),
            category="LOAN",
            embedding=[0.9, 0.2, 0.1],
            metadata={"version": "1.0"}
        ),

        VectorDocument(
            document_id="DOC-002",
            title="Mortgage Policy",
            content=(
                "Mortgage applications require "
                "income and property verification."
            ),
            category="LOAN",
            embedding=[0.8, 0.3, 0.1],
            metadata={"version": "1.0"}
        ),

        VectorDocument(
            document_id="DOC-003",
            title="Card Replacement Policy",
            content=(
                "Members should report lost cards "
                "through authorized service channels."
            ),
            category="CARD",
            embedding=[0.2, 0.9, 0.1],
            metadata={"version": "1.0"}
        ),

        VectorDocument(
            document_id="DOC-004",
            title="Fraud Reporting Policy",
            content=(
                "Suspicious transactions should "
                "be reported for investigation."
            ),
            category="FRAUD",
            embedding=[0.1, 0.2, 0.9],
            metadata={"version": "1.0"}
        )
    ]

    for document in documents:

        store.add(document)

    print(f"Indexed documents: {store.count()}")

    # Manually assigned query embedding
    question = "How do I apply for a loan?"

    query_embedding = [0.95, 0.15, 0.1]

    results = store.search(
        query=query_embedding,
        top_k=3,
        metric=SimilarityMetric.COSINE,
        min_similarity=0.7
    )

    print(f"\nQuestion: {question}")

    for result in results:

        print(
            f"\nRank: {result.rank}"
            f"\nTitle: {result.title}"
            f"\nScore: {result.score:.4f}"
            f"\nContent: {result.content}"
        )


if __name__ == "__main__":

    main()