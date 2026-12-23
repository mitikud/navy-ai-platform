from pathlib import Path
from typing import Iterator


class DocumentLoader:

    def load(
        self,
        directory: Path
    ) -> Iterator[tuple[Path, str]]:

        if not directory.is_dir():

            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        for path in sorted(
            directory.glob("*.txt")
        ):

            if not path.is_file():
                continue

            content = path.read_text(
                encoding="utf-8"
            )

            yield path, content