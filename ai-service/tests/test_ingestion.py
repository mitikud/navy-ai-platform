import json

from navy_ai.document_loader import DocumentLoader

from navy_ai.ingestion_service import IngestionService


def test_ingest_document(tmp_path):

    document = tmp_path / "policy.txt"

    document.write_text(
        "Personal loan policy",
        encoding="utf-8"
    )

    service = IngestionService(
        DocumentLoader()
    )

    result = service.ingest(tmp_path)

    assert len(result) == 1

    assert result[0].filename == "policy.txt"

    assert result[0].content == (
        "Personal loan policy"
    )


def test_skip_empty_document(tmp_path):

    document = tmp_path / "empty.txt"

    document.write_text(
        "   ",
        encoding="utf-8"
    )

    service = IngestionService(
        DocumentLoader()
    )

    result = service.ingest(tmp_path)

    assert len(result) == 0


def test_skip_duplicate_documents(tmp_path):

    for filename in ["first.txt", "second.txt"]:

        (tmp_path / filename).write_text(
            "Same policy content",
            encoding="utf-8"
        )

    service = IngestionService(
        DocumentLoader()
    )

    result = service.ingest(tmp_path)

    assert len(result) == 1


def test_export_documents(tmp_path):

    (tmp_path / "policy.txt").write_text(
        "Loan policy",
        encoding="utf-8"
    )

    service = IngestionService(
        DocumentLoader()
    )

    documents = service.ingest(tmp_path)

    output = tmp_path / "processed" / "documents.json"

    service.export(documents, output)

    data = json.loads(
        output.read_text(encoding="utf-8")
    )

    assert output.exists()

    assert len(data) == 1

    assert data[0]["content"] == "Loan policy"