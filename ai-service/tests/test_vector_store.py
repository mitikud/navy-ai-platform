import pytest

from navy_ai.retrieval_models import (
    VectorDocument,
    SimilarityMetric
)

from navy_ai.vector_store import (
    InMemoryVectorStore
)


@pytest.fixture
def store():

    vector_store = InMemoryVectorStore(
        dimension=3
    )

    documents = [

        VectorDocument(
            document_id="DOC-001",
            title="Loan Policy",
            content="Personal loan information",
            category="LOAN",
            embedding=[0.9, 0.2, 0.1]
        ),

        VectorDocument(
            document_id="DOC-002",
            title="Card Policy",
            content="Card replacement information",
            category="CARD",
            embedding=[0.1, 0.9, 0.2]
        ),

        VectorDocument(
            document_id="DOC-003",
            title="Fraud Policy",
            content="Fraud reporting information",
            category="FRAUD",
            embedding=[0.1, 0.2, 0.9]
        )
    ]

    for document in documents:

        vector_store.add(document)

    return vector_store


def test_document_count(store):

    assert store.count() == 3


def test_cosine_search(store):

    results = store.search(
        query=[0.9, 0.2, 0.1],
        top_k=1
    )

    assert len(results) == 1

    assert results[0].category == "LOAN"

    assert results[0].score == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [
        SimilarityMetric.EUCLIDEAN,
        SimilarityMetric.MANHATTAN
    ]
)
def test_distance_search(store, metric):

    results = store.search(
        query=[0.1, 0.9, 0.2],
        top_k=1,
        metric=metric
    )

    assert results[0].category == "CARD"

    assert results[0].score == pytest.approx(0.0)


def test_top_k(store):

    results = store.search(
        query=[0.9, 0.2, 0.1],
        top_k=2
    )

    assert len(results) == 2

    assert results[0].rank == 1

    assert results[1].rank == 2


def test_similarity_threshold(store):

    results = store.search(
        query=[0.9, 0.2, 0.1],
        min_similarity=0.95
    )

    assert len(results) == 1

    assert results[0].category == "LOAN"


def test_no_matching_documents(store):

    results = store.search(
        query=[-1, -1, -1],
        min_similarity=0.9
    )

    assert results == []


def test_invalid_query_dimensions(store):

    with pytest.raises(ValueError):

        store.search(
            query=[1, 2]
        )


def test_invalid_top_k(store):

    with pytest.raises(ValueError):

        store.search(
            query=[1, 2, 3],
            top_k=0
        )


def test_zero_query(store):

    with pytest.raises(ValueError):

        store.search(
            query=[0, 0, 0]
        )


def test_delete_document(store):

    assert store.delete("DOC-001") is True

    assert store.count() == 2


def test_delete_missing_document(store):

    assert store.delete("UNKNOWN") is False


def test_empty_store():

    store = InMemoryVectorStore(
        dimension=3
    )

    assert store.search([1, 2, 3]) == []


def test_invalid_document_dimension(store):

    document = VectorDocument(
        document_id="INVALID",
        title="Invalid Document",
        content="Test content",
        category="TEST",
        embedding=[1, 2]
    )

    with pytest.raises(ValueError):

        store.add(document)


def test_invalid_similarity_threshold(store):

    with pytest.raises(ValueError):

        store.search(
            query=[1, 2, 3],
            min_similarity=2.0
        )