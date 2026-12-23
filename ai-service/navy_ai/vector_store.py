import logging
import math

from navy_ai.retrieval_models import (
    SimilarityMetric,
    VectorDocument,
    SearchResult
)

from navy_ai.vector_math import (
    cosine_similarity,
    euclidean_distance,
    manhattan_distance
)


logger = logging.getLogger(__name__)


class InMemoryVectorStore:

    def __init__(self, dimension: int):

        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive"
            )

        self.dimension = dimension

        self._documents: dict[
            str, VectorDocument
        ] = {}

    def _validate_embedding(
        self,
        embedding: list[float]
    ) -> None:

        if len(embedding) != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {len(embedding)}"
            )

        if not all(
            math.isfinite(x)
            for x in embedding
        ):
            raise ValueError(
                "Embedding contains invalid numbers"
            )

        if not any(x != 0 for x in embedding):
            raise ValueError(
                "Zero embeddings are not supported"
            )

    def add(self, document: VectorDocument) -> None:

        self._validate_embedding(
            document.embedding
        )

        # Copy the document to protect stored data
        self._documents[document.document_id] = (
            document.model_copy(deep=True)
        )

        logger.info(
            "Document indexed: %s",
            document.document_id
        )

    def count(self) -> int:

        return len(self._documents)

    def delete(self, document_id: str) -> bool:

        removed = self._documents.pop(
            document_id,
            None
        )

        return removed is not None

    def _calculate_score(
        self,
        query: list[float],
        embedding: list[float],
        metric: SimilarityMetric
    ) -> float:

        if metric == SimilarityMetric.COSINE:

            return cosine_similarity(
                query,
                embedding
            )

        if metric == SimilarityMetric.EUCLIDEAN:

            return euclidean_distance(
                query,
                embedding
            )

        if metric == SimilarityMetric.MANHATTAN:

            return manhattan_distance(
                query,
                embedding
            )

        raise ValueError(
            f"Unsupported metric: {metric}"
        )

    def search(
        self,
        query: list[float],
        top_k: int = 3,
        metric: SimilarityMetric = SimilarityMetric.COSINE,
        min_similarity: float | None = None
    ) -> list[SearchResult]:

        self._validate_embedding(query)

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if not isinstance(metric, SimilarityMetric):
            raise ValueError("Invalid search metric")

        if min_similarity is not None:

            if metric != SimilarityMetric.COSINE:
                raise ValueError(
                    "Minimum similarity requires cosine metric"
                )

            if not -1 <= min_similarity <= 1:
                raise ValueError(
                    "Similarity threshold must be between -1 and 1"
                )

        scored_documents = []

        # Calculate score for every document
        for document in self._documents.values():

            score = self._calculate_score(
                query,
                document.embedding,
                metric
            )

            # Exclude results below threshold
            if (
                min_similarity is not None
                and score < min_similarity
            ):
                continue

            scored_documents.append(
                (document, score)
            )

        # Cosine: highest score first
        # Distance: lowest score first
        if metric == SimilarityMetric.COSINE:

            scored_documents.sort(
                key=lambda item: (
                    -item[1],
                    item[0].document_id
                )
            )

        else:

            scored_documents.sort(
                key=lambda item: (
                    item[1],
                    item[0].document_id
                )
            )

        results = []

        for rank, (document, score) in enumerate(
            scored_documents[:top_k],
            start=1
        ):

            results.append(
                SearchResult(
                    document_id=document.document_id,
                    title=document.title,
                    content=document.content,
                    category=document.category,
                    metadata=document.metadata.copy(),
                    score=score,
                    metric=metric,
                    rank=rank
                )
            )

        logger.info(
            "Vector search completed: "
            "metric=%s results=%s",
            metric.value,
            len(results)
        )

        return results