from navy_ai.preprocessing import clean_text
from navy_ai.validation import validate_message
import logging

from pathlib import Path

from navy_ai.document_loader import DocumentLoader

from navy_ai.ingestion_service import IngestionService


message = "  How do I apply for a loan?  "

if validate_message(message):
    print(clean_text(message))

logging.basicConfig(

    level=logging.INFO,

    format=(
        "%(asctime)s "
        "%(levelname)s "
        "%(name)s "
        "%(message)s"
    )
)

# The Python entry point
def main():
    print("Starting NavyAI")

    project_root = (
        Path(__file__).resolve().parent.parent
    )

    input_directory = (
        project_root / "knowledge-base" / "raw"
    )

    output_file = (
        project_root
        / "data"
        / "processed"
        / "documents.json"
    )

    loader = DocumentLoader()

    service = IngestionService(loader)

    documents = service.ingest(
        input_directory
    )

    service.export(
        documents,
        output_file
    )

    print(
        f"Successfully processed "
        f"{len(documents)} documents"
    )


if __name__ == "__main__":
    main()

# When Python executes this file directly, __name__ is set to "__main__".

# When another module imports this file, the guarded main() call does not execute automatically.

# This is useful for building reusable and testable modules.