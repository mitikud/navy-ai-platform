# 8. Sorting data
# Sorting documents by relevance is a fundamental part of retrieval systems.
# We will use this concept when implementing RAG.

documents = [
    {"id": "DOC-001", "score": 0.75},
    {"id": "DOC-002", "score": 0.95},
    {"id": "DOC-003", "score": 0.82}
]

ranked_documents = sorted(
    documents,
    key=lambda document: document["score"],
    reverse=True
)

print(ranked_documents)