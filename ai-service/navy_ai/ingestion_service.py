import json
import logging

from pathlib import Path

from navy_ai.dataa import Document

from navy_ai.document_loader import DocumentLoader

from navy_ai.preprocessing import (
    clean_text,
    generate_content_hash
)


logger = logging.getLogger(__name__)


class IngestionService:

    def __init__(self, loader: DocumentLoader):

        self.loader = loader

    def ingest(
        self,
        directory: Path
    ) -> list[Document]:

        documents = []

        seen_hashes = set()

        for path, raw_content in self.loader.load(
            directory
        ):

            # Normalize document content
            content = clean_text(raw_content)

            # Skip empty documents
            if not content:

                logger.warning(
                    "Empty document skipped: %s",
                    path.name
                )

                continue

            # Generate content fingerprint
            content_hash = generate_content_hash(
                content
            )

            # Detect duplicate content
            if content_hash in seen_hashes:

                logger.warning(
                    "Duplicate document skipped: %s",
                    path.name
                )

                continue

            seen_hashes.add(content_hash)

            # Create validated document object
            document = Document(

                document_id=f"DOC-{content_hash}",

                filename=path.name,

                content=content,

                source="synthetic-banking-policies",

                content_hash=content_hash
            )

            documents.append(document)

            logger.info(
                "Document processed: %s",
                path.name
            )

        return documents

    def export(
        self,
        documents: list[Document],
        output: Path
    ) -> None:

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = [
            document.model_dump(mode="json")
            for document in documents
        ]

        output.write_text(

            json.dumps(
                data,
                indent=4,
                ensure_ascii=False
            ),

            encoding="utf-8"
        )

        logger.info(
            "Exported %s documents",
            len(documents)
        )